"""Etiketli her kutuyu videoda ileri ve geri takip eder.

Etiketler tek tek karelerde duruyor, oysa kaynak saniyede altmis kare. Bir
levha iki saniye boyunca ekrandaysa aradaki 120 karede nerede oldugu optik
akisla bulunabiliyor. Bu uc ise yariyor:

1. KIMLIK. Takip baska bir etiketli kareye ulasip oradaki kutunun ustune
   oturuyorsa iki kutu ayni fiziksel levhadir. `data/signs.csv` boyle
   cikiyor. Zaman araligina bakip tahmin etmekten farkli olarak bu bir olcum.

2. EK GORUNUM. Ayni levhanin ara karelerdeki halleri (daha uzak, daha bulanik,
   baska acidan) egitim ornegi olarak yazilabiliyor. Kutuyu yine insan cizmis
   oluyor, takip yalnizca tasiyor. Bu ornekler SADECE egitime girer.

3. UNUTULAN KUTU. Takip islenmis baska bir kareye ulasiyor, levha orada duruyor
   ama kutusu yok. `audit.py queue data/track_meetings.csv` bunlari soruyor.

Takibin dogrulugu da olculebiliyor: ulastigi her etiketli karede insanin
cizdigi kutu duruyor. Betik bu ortusmeyi yazdirir.

Kullanim:
    python scripts/track_labels.py --videos "C:/Users/<kullanici>/Videos"
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from expand_frames import find_video
from metrics import iou_matrix, read_csv, read_labels, source_of, write_csv

ROOT = Path(__file__).resolve().parent.parent

#: Etiketli anin kac saniye oncesine ve sonrasina gidilecegi. Kareler cogunlukla
#: 2 ya da 4 saniye arayla secilmis, komsusuna yetisebilmesi icin ondan uzun.
REACH = 4.5
#: Egitime girecek ek gorunumler yalniz bu kadar yakindan aliniyor. Takip uzadikca
#: kutunun kaymasi buyuyor, kimlik icin sorun degil ama ornek icin sorun.
VIEW_REACH = 2.0
#: Takip bu genislikte yapiliyor. 4K karede levha yine 25-100 piksel kaliyor.
WIDTH = 2560
#: Kac karede bir takip adimi. Kaynak 60 fps, yani saniyede 30 adim.
STEP = 2
#: Ek egitim gorunumu icin kac saniyede bir kare saklanacagi.
KEEP_EVERY = 1 / 3
#: Takip edilen bolge basta elle cizilen kutuya bu kadar benzemiyorsa birakilir.
MIN_SIMILARITY = 0.55
#: Kutu bu kadar kuculunce takip guvenilmez (WIDTH olceginde piksel).
MIN_SIDE = 12.0
#: Takip edilen kutu ile elle cizilen kutu bu kadar ortusuyorsa ayni levhadir.
#: Dusuk, cunku elle cizilen kutular gevsek: arac dururken ayni levhaya cizilen iki
#: kutunun ortusmesi medyan 0.62. Iki ayri levha ise birbirine hic degmiyor.
SAME_IOU = 0.15

PATCH = 48


def patch_of(gray: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    size = (max(2, int(round(x2 - x1))), max(2, int(round(y2 - y1))))
    return cv2.resize(cv2.getRectSubPix(gray, size, center), (PATCH, PATCH),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


class Track:
    """Bir kutunun tek yondeki yolculugu."""

    def __init__(self, gray: np.ndarray, box: np.ndarray):
        self.box = box.astype(np.float64)
        self.template = patch_of(gray, box)
        self.shift = np.zeros(2)
        self.score = 1.0

    def step(self, before: np.ndarray, after: np.ndarray) -> bool:
        """Kutuyu bir sonraki kareye tasir. Emin degilse False."""
        x1, y1, x2, y2 = self.box
        w, h = x2 - x1, y2 - y1
        pad = max(48.0, 1.5 * max(w, h), 2.5 * float(np.abs(self.shift).max()))
        height, width = before.shape
        left, top = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        right, bottom = int(min(width, x2 + pad)), int(min(height, y2 + pad))
        a, b = before[top:bottom, left:right], after[top:bottom, left:right]
        zoom = 2.0 if max(w, h) < 40 else 1.0
        if zoom != 1.0:
            a = cv2.resize(a, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
            b = cv2.resize(b, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
        mask = np.zeros_like(a)
        grow = 0.08
        cv2.rectangle(mask,
                      (int((x1 - grow * w - left) * zoom), int((y1 - grow * h - top) * zoom)),
                      (int((x2 + grow * w - left) * zoom), int((y2 + grow * h - top) * zoom)),
                      255, -1)
        points = cv2.goodFeaturesToTrack(a, 80, 0.01, 2, mask=mask)
        if points is None or len(points) < 6:
            return False
        guess = points + (self.shift * zoom).astype(np.float32)
        args = dict(winSize=(17, 17), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        there, ok1, _ = cv2.calcOpticalFlowPyrLK(a, b, points, guess.copy(),
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **args)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, there, points.copy(),
                                                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **args)
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1)
        good &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 1.0
        if good.sum() < 6:
            return False
        source, target = points[good].reshape(-1, 2), there[good].reshape(-1, 2)
        move, inlier = cv2.estimateAffinePartial2D(source, target,
                                                   ransacReprojThreshold=1.5 * zoom)
        if move is None or inlier.sum() < max(5, 0.4 * good.sum()):
            return False
        scale = float(np.hypot(move[0, 0], move[1, 0]))
        if not 0.8 < scale < 1.25:
            return False
        middle = np.array([(x1 + x2) / 2 - left, (y1 + y2) / 2 - top]) * zoom
        moved = (move[:, :2] @ middle + move[:, 2]) / zoom + (left, top)
        old = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        self.shift = moved - old
        half = np.array([w, h]) * scale / 2
        self.box = np.concatenate([moved - half, moved + half])
        if min(self.box[2] - self.box[0], self.box[3] - self.box[1]) < MIN_SIDE:
            return False
        if self.box[0] < 0 or self.box[1] < 0 or self.box[2] > width or self.box[3] > height:
            return False
        self.score = similarity(self.template, patch_of(after, self.box))
        return self.score >= MIN_SIMILARITY


def follow(job) -> tuple[list, list, list[str]]:
    """Birbirine yakin etiketli karelerden olusan bir parcayi tek okumada isler."""
    video, moments, labels, out, quality = job
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    begin, end = moments[0][0] - REACH - 0.05, moments[-1][0] + REACH + 0.05
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, begin) * 1000)
    queue = list(moments)                 # siradaki etiketli kareler
    past: deque = deque()                 # (zaman, gri, jpeg, o andaki etiketli kareler)
    alive: list[tuple[str, int, float, Track]] = []
    views, meetings, written = [], [], set()
    missed: list[str] = []
    count, last_kept = 0, -1e9
    source = source_of(moments[0][1])

    def note(origin: str, k: int, start: float, track: Track, now: float, frames: list[str],
             data, size: tuple[int, int]) -> None:
        w, h = size
        box = track.box / (w, h, w, h)
        for frame in frames:              # elle etiketlenmis bir kareye ulasildi
            real = np.array([b[1:] for b in labels[frame]]).reshape(-1, 4)
            if len(real):
                row = iou_matrix(box[None], real)[0]
                j = int(row.argmax())
                hit, overlap, kind = j, round(float(row[j]), 3), labels[frame][j][0]
            else:
                hit, overlap, kind = -1, 0.0, -1
            meetings.append((origin, k, frame, hit, overlap, round(now - start, 3),
                             round(track.score, 3), labels[origin][k][0], kind,
                             *(round(float(v), 6) for v in box)))
        if not frames and data is not None and abs(now - start) <= VIEW_REACH:
            name = f"{source}_{int(round(now * 1000)):08d}"
            if name not in written:
                data.tofile(str(out / f"{name}.jpg"))
                written.add(name)
            views.append((name, origin, k, labels[origin][k][0],
                          *(round(float(v), 6) for v in box), round(track.score, 3)))

    while cap.grab():
        now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if now < begin:
            continue
        if now > end:
            break
        while queue and now > queue[0][0] + 0.008:
            missed.append(queue.pop(0)[1])
        # Liste, cunku ayni an iki ayri adla saklanmis olabiliyor.
        labelled = []
        while queue and abs(now - queue[0][0]) <= 0.008:
            labelled.append(queue.pop(0)[1])
        count += 1
        if not labelled and count % STEP:
            continue
        ok, image = cap.retrieve()
        if not ok:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] != WIDTH:
            gray = cv2.resize(gray, (WIDTH, round(gray.shape[0] * WIDTH / gray.shape[1])),
                              interpolation=cv2.INTER_AREA)
        size = (gray.shape[1], gray.shape[0])
        data = None
        useful = (any(now - start <= VIEW_REACH for _, _, start, _ in alive)
                  or (queue and queue[0][0] - now <= VIEW_REACH))
        if useful and not labelled and now - last_kept >= KEEP_EVERY - 1e-3:
            _, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            last_kept = now

        if past:                          # ileri takipler bir adim yurur
            still = []
            for origin, k, start, track in alive:
                if now - start <= REACH and track.step(past[-1][1], gray):
                    note(origin, k, start, track, now, labelled, data, size)
                    still.append((origin, k, start, track))
            alive = still

        past.append((now, gray, data, labelled))
        while past and now - past[0][0] > REACH + 0.1:
            past.popleft()

        for origin in labelled:
            for k, box in enumerate(labels[origin]):
                start_box = np.array(box[1:]) * (*size, *size)
                alive.append((origin, k, now, Track(gray, start_box)))
                track = Track(gray, start_box)          # ayni kutu bir de geriye
                twins = [f for f in labelled if f != origin]
                if twins:
                    note(origin, k, now, track, now, twins, None, size)
                newer = gray
                for then, older, kept, frames in list(past)[-2::-1]:
                    if now - then > REACH or not track.step(newer, older):
                        break
                    note(origin, k, now, track, then, frames, kept, size)
                    newer = older
    cap.release()
    return views, meetings, missed + [frame for _, frame in queue]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--times", type=Path, default=ROOT / "data" / "frame_times.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "frames_tracked")
    parser.add_argument("--quality", type=int, default=93)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Yalniz ilk N parca (deneme)")
    args = parser.parse_args(argv)

    labels = read_labels()
    times = {r["frame"]: float(r["seconds"]) for r in read_csv(args.times)}
    args.out.mkdir(parents=True, exist_ok=True)

    by_source: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for frame, seconds in times.items():
        # Bos kareler de giriyor: takip oraya ulasirsa "burada levha var ama
        # etiketi yok" demektir ve bu da raporlanir.
        by_source[source_of(frame)].append((seconds, frame))
    jobs = []
    for source, moments in by_source.items():
        video = find_video(source, args.videos)
        if video is None:
            raise SystemExit(f"Video bulunamadi: {source}")
        parts: list[list[tuple[float, str]]] = []
        for moment in sorted(moments):
            if parts and moment[0] - parts[-1][-1][0] <= 2 * REACH:
                parts[-1].append(moment)
            else:
                parts.append([moment])
        jobs += [(video, part, labels, args.out, args.quality) for part in parts
                 if any(labels[frame] for _, frame in part)]
    if args.limit:
        jobs = jobs[:: max(1, len(jobs) // args.limit)][: args.limit]

    views, meetings, missed = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (v, m, lost) in enumerate(pool.map(follow, jobs), 1):
            views += v
            meetings += m
            missed += lost
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)} parca, {len(views)} ek gorunum", flush=True)

    write_csv(ROOT / "data" / "tracks.csv",
              ("frame", "origin", "box", "class", "x1", "y1", "x2", "y2", "similarity"),
              sorted(views))
    write_csv(ROOT / "data" / "track_meetings.csv",
              ("origin", "box", "frame", "hit", "iou", "seconds", "similarity",
               "class", "hit_class", "x1", "y1", "x2", "y2"), sorted(meetings))
    print(f"\n{len(views)} ek gorunum, {len({v[0] for v in views})} kare")
    if missed:
        print(f"{len(missed)} etiketli kare videoda yakalanamadi: {', '.join(missed[:5])}")
    same = [m for m in meetings if m[4] >= SAME_IOU]
    print(f"baska etiketli kareye ulasan {len(meetings)} takip, "
          f"{len(same)} tanesi elle cizilen bir kutunun ustunde")
    if same:
        ious = np.array([m[4] for m in same])
        print(f"o kutularla ortusme: medyan {np.median(ious):.2f}, "
              f"%10'luk dilim {np.quantile(ious, 0.1):.2f}")
        print(f"sinifi farkli yazilmis: {sum(m[7] != m[8] for m in same)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
