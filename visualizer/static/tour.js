/* Step-by-step tour of Leaffliction: slides, formulas with the real numbers
   of one validation image, and the code that computes each of them. */
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const INSTANT = params.get('reveal') === 'all';

/* ---------- number and math helpers ---------- */

function fmt(x, d) {
  if (typeof x !== 'number' || !Number.isFinite(x)) return String(x);
  const a = Math.abs(x);
  let s;
  if (d !== undefined) s = a.toFixed(d);
  else if (Number.isInteger(x)) s = a.toLocaleString('ru').replace(/ /g, ' ');
  else if (a >= 100) s = a.toFixed(1);
  else if (a >= 1) s = a.toFixed(3);
  else if (a === 0) s = '0';
  else if (a < 0.001) s = a.toExponential(2).replace(/e-0?/, '·10<sup>−') + '</sup>';
  else s = a.toFixed(4);
  return (x < 0 ? '−' : '') + s;
}
const pct = (x, d = 2) => `${(100 * x).toFixed(d)}%`;
const v = (name, sub, sup) => `<i>${name}</i>${sub !== undefined ? `<sub>${sub}</sub>` : ''}${sup !== undefined ? `<sup>${sup}</sup>` : ''}`;
const frac = (a, b) => `<span class="frac"><span>${a}</span><span>${b}</span></span>`;
const sqrt = (x) => `<span class="sqrt"><svg class="rad-sign" viewBox="0 0 12 40" preserveAspectRatio="none"><path d="M0,24 L3,21 L7,38 L12,0.75"/></svg><span class="rad">${x}</span></span>`;
const sum = (lo, hi) => `<span class="big-op">Σ</span>${lo ? `<sub>${lo}</sub>` : ''}${hi ? `<sup>${hi}</sup>` : ''}`;
const mat = (rows) => `<span class="mat"><span class="br">[</span><table>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</table><span class="br">]</span></span>`;
const code = (ref, ...pats) => ({ ref, pats });

const P = {
  data: 'leaffliction/data/dataset.py', aug: 'leaffliction/augmentation/transforms.py',
  bal: 'leaffliction/augmentation/balance.py', mask: 'leaffliction/transformation/mask.py',
  feat: 'leaffliction/transformation/features.py', net: 'leaffliction/model/network.py',
  pre: 'leaffliction/model/preprocessing.py', store: 'leaffliction/model/storage.py',
  trn: 'leaffliction/training/trainer.py', eva: 'leaffliction/training/evaluation.py',
  lrn: 'leaffliction/training/learnings.py', prd: 'leaffliction/prediction/predictor.py',
  plot: 'leaffliction/plots/distribution.py',
};

const CH = ['Обзор', 'Данные', 'Аугментация', 'Разбиение', 'Трансформация', 'Вход сети',
  'Свёртка', 'BN · ReLU · Pool', 'Голова', 'Softmax · Loss', 'Обучение', 'Предсказание'];

/* ---------- the slides ---------- */

function buildSlides(d) {
  const ex = d.example, classes = d.overview.classes;
  const ds = d.dataset, row = ds.rows.find((r) => r.name === ex.cls);
  const A = Object.fromEntries(d.augment.items.map((a) => [a.name, a.p]));
  const T = d.transform, pre = d.preprocess, cv = d.conv, bn = d.bn, pool = d.pool;
  const ar = d.arch, hd = d.head, sm = d.softmax, L = d.loss, g = d.grad, tr = d.train, H = d.history;
  const pred = classes[hd.pred], ptrue = sm.p[hd.true];
  const big = ds.rows.reduce((a, b) => (b.n > a.n ? b : a)), small = ds.rows.reduce((a, b) => (b.n < a.n ? b : a));
  const plantTotal = ds.plants[row.plant];
  const t = cv.terms;
  const img = (k) => T.images[k];

  return [
    { ch: 0, scene: 'overview', title: 'От фотографии листа к диагнозу',
      lead: `Одна картинка из validation, <b>${ex.cls}/${ex.file}</b>, проходит весь путь: данные → аугментация → маска листа → свёрточная сеть → вероятности 8 классов. Все числа ниже посчитаны на ней прямо сейчас.`,
      caption: 'Слева направо: вход 128×128×3, четыре свёрточных блока (карты признаков — настоящие активации этой картинки), global average pooling и 8 выходов.',
      refs: [`${P.net}:LeafNet.forward`, `${P.net}:LeafNet.__init__`],
      frags: [
        { t: 'formula', label: 'вся сеть — одна функция', gen: `${v('ŷ')} = argmax softmax( ${v('f', 'θ')}(${v('x')}) )`,
          sub: (n) => `${v('x')} = ${ex.cls}/${ex.file}, &nbsp; max ${v('p')} = ${n(sm.p[hd.pred], 4)}`, res: `${v('ŷ')} = ${pred}`,
          code: code(`${P.net}:LeafNet.forward`, 'return self.head(self.features(x))') },
        { t: 'formula', label: 'сколько чисел учится', gen: `|θ| = ${sum('блоки', '')} (9·${v('c', 'in')}·${v('c', 'out')} + 9·${v('c', 'out')}² + 4·${v('c', 'out')}) + (256·8 + 8)`,
          sub: (n) => ar.layers.map((l) => n(l.params)).join(' + ') + ` + ${n(ar.head)}`, res: fmt(ar.total),
          note: 'BatchNorm хранит γ, β (учатся) и μ, σ² (статистика) — отсюда 4 на канал; у свёрток нет bias',
          code: code(`${P.net}:LeafNet.__init__`, 'conv_block(3, 32)', 'nn.Linear(256, n_classes)') },
        { t: 'text', html: '<b>Программы сабжекта</b> — тонкие обёртки над пакетом <b>leaffliction/</b>: Distribution.py → data, Augmentation.py → augmentation, Transformation.py → transformation, train.py → training, predict.py → prediction.' },
      ] },

    { ch: 1, scene: 'data', title: `Датасет: ${ds.rows.length} классов, ${fmt(ds.total)} фото`,
      lead: 'Класс — это папка с картинками, его имя — имя папки. Distribution.py считает файлы и рисует круговую и столбчатую диаграммы по каждому растению.',
      caption: 'Высота столбца — число фото в классе. Зелёные — здоровые листья, оранжевые — болезни.',
      refs: [`${P.data}:find_class_dirs`, `${P.data}:count_by_plant`, `${P.plot}:plot_plant`],
      frags: [
        { t: 'formula', label: `класс ${ex.cls}`, gen: `${v('n', 'c')} = | картинки в папке ${v('c')} |`, sub: (n) => `${n(row.train)} в train + ${n(row.val)} в validation`, res: fmt(row.n),
          code: code(`${P.data}:find_class_dirs`, 'images = list_images(dirpath)', 'classes.setdefault(name, []).extend(images)') },
        { t: 'formula', label: `доля в растении ${row.plant}`, gen: `share = ${frac(v('n', 'c'), `${sum('c ∈ plant', '')} ${v('n', 'c')}`)} · 100%`, sub: (n) => `${frac(n(row.n), n(plantTotal))} · 100%`, res: pct(row.n / plantTotal, 1),
          code: code(`${P.plot}:plot_plant`, 'autopct', 'ax_bar.bar(names, values') },
        { t: 'formula', label: 'дисбаланс классов', gen: `${frac(`max ${v('n', 'c')}`, `min ${v('n', 'c')}`)}`, sub: (n) => `${frac(`${n(big.n)} (${big.name})`, `${n(small.n)} (${small.name})`)}`, res: `${(big.n / small.n).toFixed(2)} раза`,
          note: 'на таком наборе сеть чаще угадывала бы большой класс — поэтому дальше балансируем аугментацией',
          code: code(`${P.data}:count_by_plant`, 'plants.setdefault(plant_of(name), {})[name] = len(images)') },
      ] },

    { ch: 2, scene: 'augment', title: 'Аугментация: отражение, поворот, перспектива',
      lead: 'Из одной картинки — шесть новых. Лист и болезнь те же, а для сети это новый пример. Параметры случайные; ниже — те, что выпали для этой картинки.',
      caption: 'В центре — оригинал, по кругу — 6 аугментаций этой же картинки.',
      refs: [`${P.aug}:flip`, `${P.aug}:rotate`, `${P.aug}:skew`],
      frags: [
        { t: 'images', items: d.augment.items.map((a) => [a.image, a.name]) },
        { t: 'formula', s3d: 0, label: 'Flip: зеркально по горизонтали', gen: `${v('x′')} = ${v('W')} − 1 − ${v('x')}`, sub: (n) => `${n(A.Flip.w)} − 1 − ${n(A.Flip.x)}`, res: fmt(A.Flip.x2),
          code: code(`${P.aug}:flip`, 'cv2.flip(img, 1)') },
        { t: 'formula', s3d: 1, label: `Rotate: θ = ${A.Rotate.angle}° вокруг центра`,
          gen: `${mat([[v('x′')], [v('y′')]])} = ${mat([['cos θ', 'sin θ'], ['−sin θ', 'cos θ']])} ${mat([[`${v('x')} − ${v('c', 'x')}`], [`${v('y')} − ${v('c', 'y')}`]])} + ${mat([[v('c', 'x')], [v('c', 'y')]])}`,
          sub: (n) => `${mat([[n(A.Rotate.cos), n(A.Rotate.sin)], [n(-A.Rotate.sin), n(A.Rotate.cos)]])} · ${mat([[`${A.Rotate.x} − 128`], [`${A.Rotate.y} − 128`]])} + ${mat([['128'], ['128']])}`,
          res: `(${A.Rotate.x}, ${A.Rotate.y}) → (${A.Rotate.x2}, ${A.Rotate.y2})`, note: '|θ| ∈ [15°, 45°], знак случайный; края заполняются отражением (BORDER_REFLECT)',
          code: code(`${P.aug}:rotate`, 'angle = rng.choice([-1, 1]) * rng.uniform(15, 45)', 'cv2.getRotationMatrix2D') },
        { t: 'formula', s3d: 2, label: 'Skew: перспектива, одна сторона прижата', gen: `сдвиг угла = ${v('d')} · ${v('W')}, &nbsp; ${v('d')} ∈ [0.10, 0.25]`, sub: (n) => `${n(A.Skew.d)} × 256`, res: `${A.Skew.px} px, сторона: ${A.Skew.side === 'left' ? 'левая' : 'правая'}`,
          note: '4 угла → 4 новых угла: OpenCV решает систему и находит матрицу перспективы 3×3',
          code: code(`${P.aug}:skew`, 'd = rng.uniform(0.1, 0.25)', 'cv2.getPerspectiveTransform') },
      ] },

    { ch: 2, scene: 'augment', title: 'Аугментация: сдвиг, кадр, волна',
      lead: 'Ещё три искажения. Все шесть сохраняют размер картинки 256×256, поэтому дальше их можно смешивать с оригиналами.',
      caption: 'Подсвечена аугментация из текущей формулы.',
      refs: [`${P.aug}:shear`, `${P.aug}:crop`, `${P.aug}:distortion`],
      frags: [
        { t: 'formula', s3d: 3, label: 'Shear: строки сдвигаются пропорционально высоте', gen: `${v('x′')} = ${v('x')} + ${v('s')} · (${v('y')} − ${frac(v('H'), 2)})`, sub: (n) => `${n(A.Shear.x)} + ${n(A.Shear.s)} · (${n(A.Shear.y)} − 128)`, res: fmt(A.Shear.x2),
          note: '|s| ∈ [0.15, 0.30]', code: code(`${P.aug}:shear`, 's = rng.choice([-1, 1]) * rng.uniform(0.15, 0.3)', 'm = np.float32([[1, s, -s * h / 2], [0, 1, 0]])') },
        { t: 'formula', s3d: 4, label: 'Crop: вырезать и растянуть обратно', gen: `сторона = ⌊${v('W')} · ${v('k')}⌋, &nbsp; zoom = ${frac(v('W'), 'сторона')}`, sub: (n) => `⌊256 × ${n(A.Crop.scale)}⌋ = ${n(A.Crop.cw)}, &nbsp; ${frac('256', n(A.Crop.cw))}`, res: `×${(256 / A.Crop.cw).toFixed(2)}, окно с (${A.Crop.x}, ${A.Crop.y})`,
          code: code(`${P.aug}:crop`, 'scale = rng.uniform(0.7, 0.85)', 'cv2.resize(img[y:y + ch, x:x + cw]') },
        { t: 'formula', s3d: 5, label: 'Distortion: синусная волна', gen: `${v('x′')} = ${v('x')} + ${v('A')} · sin(${frac(`2π${v('y')}`, v('T'))})`, sub: (n) => `${n(A.Distortion.x)} + ${n(A.Distortion.amp)} · sin(${frac(`2π · ${n(A.Distortion.y)}`, n(A.Distortion.period))})`, res: fmt(A.Distortion.x2),
          note: 'по y — так же, с cos(2πx/T): пиксели берутся из сдвинутых мест (cv2.remap)',
          code: code(`${P.aug}:distortion`, 'map_x = xs + amp * np.sin(2 * np.pi * ys / period)', 'cv2.remap') },
      ] },

    { ch: 3, scene: 'split', title: 'Validation отделяется до аугментации',
      lead: 'train.py сначала делит исходные фото каждого класса 80/20 и только потом аугментирует train. Иначе копии одной картинки попали бы в обе части, и точность была бы нечестной.',
      caption: 'Нижняя часть столбца — train, верхняя (синяя) — validation.',
      refs: [`${P.data}:split`, 'train.py:main'],
      frags: [
        { t: 'formula', label: `класс ${ex.cls}`, gen: `${v('n', 'val')} = round(${v('n', 'c')} · 0.2)`, sub: (n) => `round(${n(row.n)} × 0.2)`, res: `${row.val} в validation, ${row.train} в train`,
          code: code(`${P.data}:split`, 'rng.shuffle(images)', 'n_val = min(max(1, round(len(images) * val_ratio))', 'val[name], train[name] = images[:n_val], images[n_val:]') },
        { t: 'formula', label: 'по всем классам', gen: `${v('N', 'val')} = ${sum('c', '')} ${v('n', 'val,c')}`, sub: (n) => ds.rows.map((r) => n(r.val)).join(' + '), res: `${fmt(ds.val_total)} фото (≥ 100 по чек-листу), train: ${fmt(ds.total - ds.val_total)}`,
          code: code('train.py:main', 'train, val = split(classes, args.val_ratio, rng)', 'copy_validation(val') },
        { t: 'text', html: 'Перемешивание — <b>random.Random(42)</b>: при каждом запуске одинаковое разбиение, его можно повторить.' },
      ] },

    { ch: 3, scene: 'balance', title: 'Балансировка train аугментацией',
      lead: 'Каждый класс train добивается аугментированными копиями до размера самого большого. Каждая пара (картинка, аугментация) используется не больше одного раза.',
      caption: 'Тёмная часть — исходные фото train, светлая — добавленные аугментации, плоскость — цель.',
      refs: [`${P.bal}:balance_classes`],
      frags: [
        { t: 'formula', label: 'цель — самый большой класс train', gen: `target = max<sub>c</sub> ${v('n', 'train,c')}`, sub: () => `max(${ds.rows.map((r) => r.train).join(', ')})`, res: fmt(ds.target),
          code: code(`${P.bal}:balance_classes`, 'target = max(len(v) for v in classes.values())') },
        { t: 'formula', label: `сколько добавить в ${ex.cls}`, gen: `needed = target − ${v('n', 'train')}`, sub: (n) => `${n(ds.target)} − ${n(row.train)}`, res: fmt(ds.target - row.train),
          code: code(`${P.bal}:balance_classes`, 'needed = max(0, target - len(images))') },
        { t: 'formula', label: 'хватит ли вариантов', gen: `${v('n', 'train')} × 6 ≥ needed`, sub: (n) => `${n(row.train)} × 6 = ${n(row.train * 6)} ≥ ${n(ds.target - row.train)}`, res: row.train * 6 >= ds.target - row.train ? 'да' : 'нет — предупреждение',
          code: code(`${P.bal}:balance_classes`, 'pairs = [(p, a) for p in images for a in AUGMENTATIONS]', 'rng.shuffle(pairs)') },
        { t: 'formula', label: 'итоговый train', gen: `${v('K')} × target`, sub: (n) => `${n(ds.rows.length)} × ${n(ds.target)}`, res: `${fmt(ds.train_total)} картинок`,
          code: code('train.py:main', 'balance_classes(train, args.directory, aug_dir, rng)') },
      ] },

    { ch: 4, scene: 'transform', title: 'Маска листа: порог Оцу',
      lead: 'Лист жёлто-зелёный и насыщенный, фон — серо-фиолетовый. Порог Оцу находит лучшее разделение по каналу b (LAB) и по насыщенности S (HSV).',
      caption: 'Слои снизу вверх: оригинал, маска, лист без фона, ROI, анализ формы, ориентиры.',
      refs: [`${P.mask}:leaf_mask`, `${P.mask}:apply_mask`],
      frags: [
        { t: 'images', items: [[img('original'), 'оригинал'], [img('mask'), 'маска'], [img('Masked'), 'лист без фона']] },
        { t: 'formula', s3d: 1, label: 'порог Оцу по каналу b (LAB)', gen: `${v('t')}* = argmax<sub>t</sub> ${v('ω', 0)}${v('ω', 1)}(${v('μ', 0)} − ${v('μ', 1)})²`,
          sub: (n) => `${n(T.otsu_b.w0)} · ${n(T.otsu_b.w1)} · (${n(T.otsu_b.mu0)} − ${n(T.otsu_b.mu1)})² = ${n(T.otsu_b.var_b)}`, res: `${v('t')}* = ${T.otsu_b.t}`,
          note: 'ω — доли пикселей ниже/выше порога, μ — их средние; это максимум межклассовой дисперсии по всем 256 порогам',
          code: code(`${P.mask}:leaf_mask`, 'b = cv2.GaussianBlur(lab[:, :, 2], (5, 5), 0)', 'cv2.THRESH_OTSU') },
        { t: 'formula', s3d: 1, label: `насыщенность пикселя в центре листа (${Math.round(T.cx)}, ${Math.round(T.cy)})`, gen: `${v('S')} = 255 · ${frac(`max − min`, 'max')} &nbsp; из (B, G, R)`,
          sub: (n) => `255 · ${frac(`${n(T.pixel.max)} − ${n(T.pixel.min)}`, n(T.pixel.max))}, &nbsp; (B,G,R) = (${T.pixel.b}, ${T.pixel.g}, ${T.pixel.r})`, res: `${v('S')} = ${T.pixel.s} ${T.pixel.s > T.otsu_s.t ? '>' : '≤'} ${v('t', 'S')} = ${T.otsu_s.t} → ${T.pixel.s > T.otsu_s.t ? 'лист' : 'не лист'}`,
          code: code(`${P.mask}:leaf_mask`, 's = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)', 'cv2.THRESH_OTSU') },
        { t: 'formula', s3d: 1, label: 'итоговая маска', gen: `mask = (${v('b')} > ${v('t', 'b')}) ∨ (${v('S')} > ${v('t', 'S')}) → open, close → самый большой контур`,
          sub: (n) => `${frac(n(T.leaf), n(T.pixels))}`, res: `${pct(T.leaf / T.pixels, 1)} картинки — лист`,
          note: 'opening убирает шум, closing и заливка контура закрывают дыры от тёмных пятен болезни',
          code: code(`${P.mask}:leaf_mask`, 'mask = cv2.bitwise_or(mb, ms)', 'cv2.MORPH_OPEN', 'largest = max(contours, key=cv2.contourArea)') },
      ] },

    { ch: 4, scene: 'transform', title: 'Признаки листа: ROI, форма, ориентиры',
      lead: 'По маске считаются геометрические признаки. Transformation.py показывает их картинками; сеть учится на пикселях сама, а маска нужна для анализа и отображения в predict.py.',
      caption: 'Подсвечен слой текущей трансформации.',
      refs: [`${P.feat}:analyze_object`, `${P.feat}:roi_objects`, `${P.feat}:pseudolandmarks`, `${P.mask}:disease_mask`],
      frags: [
        { t: 'images', items: [[img('ROI'), 'ROI'], [img('Analyze'), 'Analyze'], [img('Landmarks'), 'Landmarks'], [img('Blur'), 'Gaussian blur']] },
        { t: 'formula', s3d: 4, label: 'центр масс листа (моменты контура)', gen: `${v('c', 'x')} = ${frac(v('M', 10), v('M', '00'))}, &nbsp; ${v('c', 'y')} = ${frac(v('M', '01'), v('M', '00'))}`,
          sub: (n) => `${frac(n(T.m10), n(T.m00))}, &nbsp; ${frac(n(T.m01), n(T.m00))}`, res: `(${T.cx}, ${T.cy})`, note: `M00 — площадь контура; ROI = boundingRect: x=${T.box[0]}, y=${T.box[1]}, ${T.box[2]}×${T.box[3]}`,
          code: code(`${P.feat}:analyze_object`, 'm = cv2.moments(cnt)', 'cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])') },
        { t: 'formula', s3d: 3, label: 'доля больных пикселей', gen: `здоров ⇔ 30 ≤ ${v('H')} ≤ 90 ∧ ${v('S')} > 40 ∧ ${v('V')} > 40, &nbsp; ${frac('|болезнь|', '|лист|')}`,
          sub: (n) => frac(n(T.disease), n(T.leaf)), res: pct(T.disease / T.leaf, 1),
          code: code(`${P.mask}:disease_mask`, 'healthy = (h >= 30) & (h <= 90) & (s > 40) & (v > 40)') },
        { t: 'formula', s3d: 5, label: 'псевдо-ориентиры', gen: '20 горизонтальных полос: левый край, правый край, середина', sub: () => '3 × 20 точек', res: 'до 60 точек контура',
          code: code(`${P.feat}:pseudolandmarks`, 'for y in np.linspace(ys[0], ys[-1], n).astype(int):') },
      ] },

    { ch: 5, scene: 'input', title: 'Вход сети: 128×128×3 числа около нуля',
      lead: 'Картинка уменьшается вдвое, BGR → RGB, байты 0…255 превращаются в числа −1…1. Так сеть видит каждую картинку одинаково.',
      caption: `Подсвечен пиксель (${pre.r}, ${pre.c}) входа.`,
      refs: [`${P.pre}:preprocess`, `${P.pre}:to_tensor`],
      frags: [
        { t: 'formula', label: `256 → 128: INTER_AREA усредняет блок 2×2 (канал R, пиксель ${pre.r},${pre.c})`, gen: `${v('v')} = ${frac('1', '4')} ${sum('2×2', '')} ${v('v', 'ij')}`,
          sub: (n) => `${frac('1', '4')} (${pre.block.flat().map((x) => n(x)).join(' + ')})`, res: `${v('v')} = ${pre.v}`,
          code: code(`${P.pre}:preprocess`, 'cv2.INTER_AREA', 'cv2.COLOR_BGR2RGB') },
        { t: 'formula', label: 'нормализация в [−1, 1]', gen: `${v('x')} = ${frac(`${v('v')} / 255 − 0.5`, '0.5')}`, sub: (n) => frac(`${n(pre.v)} / 255 − 0.5`, '0.5'), res: fmt(pre.x),
          code: code(`${P.pre}:to_tensor`, 'permute(0, 3, 1, 2).float().div_(255.0)', 'return (x - 0.5) / 0.5') },
        { t: 'formula', label: 'форма тензора', gen: `(${v('H')}, ${v('W')}, 3) → (3, ${v('H')}, ${v('W')})`, sub: () => '(128, 128, 3) → (3, 128, 128)', res: `${fmt(3 * 128 * 128)} чисел на картинку`,
          code: code(`${P.pre}:to_tensor`, 'permute(0, 3, 1, 2)') },
      ] },

    { ch: 6, scene: 'conv', title: 'Свёртка 3×3: один и тот же фильтр по всей картинке',
      lead: 'Фильтр — 27 весов (3×3 по каждому из R, G, B). Он скользит по картинке и в каждой точке считает взвешенную сумму соседей. 32 фильтра → 32 карты признаков.',
      caption: `Окно 3×3 на входе в точке (${cv.r}, ${cv.c}) и результат на карте канала ${cv.k}.`,
      refs: [`${P.net}:conv_block`, `${P.net}:LeafNet.__init__`],
      frags: [
        { t: 'formula', label: `канал ${cv.k}, точка (${cv.r}, ${cv.c})`, gen: `${v('z', 'k')}(${v('r')},${v('c')}) = ${sum('ch', '')}${sum('i,j', '')} ${v('w', 'k')}[ch,i,j] · ${v('x')}[ch, ${v('r')}+i−1, ${v('c')}+j−1]`,
          sub: (n) => `${t.slice(0, 3).map((q) => `${n(q.w)}·${n(q.x)}`).join(' + ')} + … <span style="color:var(--muted)">(ещё ${t.length - 3})</span>`, res: fmt(cv.z),
          note: 'bias не нужен: сразу после свёртки идёт BatchNorm со своим сдвигом β',
          code: code(`${P.net}:conv_block`, 'nn.Conv2d(cin, cout, 3, padding=1, bias=False)') },
        { t: 'formula', label: 'размер выхода (padding = 1, stride = 1)', gen: `${v('H', 'out')} = ${frac(`${v('H')} + 2${v('p')} − ${v('k')}`, v('s'))} + 1`, sub: (n) => `${frac(`${n(128)} + 2 − 3`, '1')} + 1`, res: '128 — размер сохраняется',
          code: code(`${P.net}:conv_block`, 'padding=1') },
        { t: 'formula', label: 'весов в первой свёртке', gen: `${v('k')}² · ${v('c', 'in')} · ${v('c', 'out')}`, sub: (n) => `${n(9)} · ${n(3)} · ${n(cv.cout)}`, res: fmt(9 * 3 * cv.cout),
          note: 'полносвязный слой на 49 152 входа и столько же выходов потребовал бы 2.4 млрд весов',
          code: code(`${P.net}:LeafNet.__init__`, 'conv_block(3, 32)') },
        { t: 'table', html: `<table class="tbl"><tr><th>блок</th><th>вход</th><th>выход</th><th>параметров</th></tr>${ar.layers.map((l, i) => `<tr><td>${i + 1}</td><td>${l.in}²×${l.cin}</td><td>${l.out}²×${l.cout}</td><td>${fmt(l.params)}</td></tr>`).join('')}<tr><td>голова</td><td>8²×256</td><td>${ar.classes}</td><td>${fmt(ar.head)}</td></tr></table>` },
      ] },

    { ch: 7, scene: 'pool', title: 'BatchNorm, ReLU и max-pool',
      lead: 'После каждой свёртки: нормировка (BatchNorm), отсечение отрицательного (ReLU), и в конце блока — уменьшение вдвое (max-pool 2×2).',
      caption: `Окно 2×2 карты канала ${pool.k} блока 1 и его максимум на карте 64×64.`,
      refs: [`${P.net}:conv_block`, `${P.trn}:recalibrate_bn`],
      frags: [
        { t: 'formula', label: `BatchNorm того же канала ${cv.k}`, gen: `${v('y')} = γ · ${frac(`${v('z')} − μ`, sqrt('σ² + ε'))} + β`,
          sub: (n) => `${n(bn.gamma)} · ${frac(`${n(cv.z)} − ${n(bn.mu)}`, sqrt(`${n(bn.var)} + 10<sup>−5</sup>`))} + ${n(bn.beta)}`, res: fmt(bn.y),
          note: 'μ, σ² — статистика канала по всему train (пересчитана в конце обучения), γ, β — обучаемые',
          code: code(`${P.net}:conv_block`, 'nn.BatchNorm2d(cout)') },
        { t: 'formula', label: 'ReLU', gen: `${v('a')} = max(0, ${v('y')})`, sub: (n) => `max(0, ${n(bn.y)})`, res: fmt(bn.relu),
          note: 'без нелинейности 8 свёрток схлопнулись бы в одну линейную',
          code: code(`${P.net}:conv_block`, 'nn.ReLU(inplace=True)') },
        { t: 'formula', label: `max-pool 2×2, канал ${pool.k}, выход (${pool.r}, ${pool.c})`, gen: `${v('m')} = max ${mat([[v('a', 11), v('a', 12)], [v('a', 21), v('a', 22)]])}`,
          sub: (n) => `max ${mat(pool.window.map((r) => r.map((x) => n(x))))}`, res: fmt(pool.max),
          note: '128 → 64 → 32 → 16 → 8: каждый блок вдвое уменьшает карту и вдвое увеличивает число каналов',
          code: code(`${P.net}:conv_block`, 'nn.MaxPool2d(2)') },
        { t: 'formula', label: 'статистика BN после обучения', gen: 'μ, σ² ← среднее по всем картинкам train', sub: () => 'momentum = None → точное среднее', res: 'предсказания стабильны',
          code: code(`${P.trn}:recalibrate_bn`, 'm.reset_running_stats()', 'm.momentum = None') },
      ] },

    { ch: 8, scene: 'head', title: 'Голова: 256 признаков → 8 оценок',
      lead: 'Global average pooling сворачивает каждую из 256 карт 8×8 в одно число. Полносвязный слой превращает 256 чисел в 8 оценок (логитов) — по одной на класс.',
      caption: 'Решётка 16×16 — 256 признаков после GAP (высота — значение), справа — 8 выходов.',
      refs: [`${P.net}:LeafNet.__init__`],
      frags: [
        { t: 'formula', s3d: 1, label: `GAP, канал ${hd.j} (самый сильный)`, gen: `${v('g', 'j')} = ${frac('1', '64')} ${sum('r,c', '')} ${v('F', 'j')}(${v('r')},${v('c')})`, sub: (n) => frac(n(hd.cell_sum), '64'), res: fmt(hd.gj),
          code: code(`${P.net}:LeafNet.__init__`, 'nn.AdaptiveAvgPool2d(1)', 'nn.Flatten()') },
        { t: 'formula', s3d: 2, label: `логит класса ${pred}`, gen: `${v('z', 'c')} = ${sum('j=1', '256')} ${v('W', 'cj')} ${v('g', 'j')} + ${v('b', 'c')}`,
          sub: (n) => `${hd.top.map((q) => `${n(q.w)}·${n(q.g)}`).join(' + ')} + … + ${n(hd.bias)}`, res: fmt(hd.logits[hd.pred]),
          note: 'Dropout(0.3) обнуляет 30% признаков только при обучении — сеть не опирается на один признак',
          code: code(`${P.net}:LeafNet.__init__`, 'nn.Dropout(0.3)', 'nn.Linear(256, n_classes)') },
        { t: 'table', html: `<table class="tbl"><tr><th>класс</th><th>логит z</th></tr>${classes.map((c, i) => `<tr class="${i === hd.pred ? 'me' : ''}"><td>${c}</td><td>${fmt(hd.logits[i])}</td></tr>`).join('')}</table>` },
      ] },

    { ch: 9, scene: 'softmax', title: 'Softmax и функция потерь',
      lead: 'Softmax превращает логиты в вероятности. Cross-entropy со сглаживанием меток (label smoothing) измеряет, насколько они далеки от правильного ответа.',
      caption: 'Длина столбца — вероятность класса.',
      refs: [`${P.prd}:predict`, `${P.trn}:train_model`],
      frags: [
        { t: 'formula', s3d: 1, label: 'softmax, численно устойчивый', gen: `${v('p', 'c')} = ${frac(`e<sup>z<sub>c</sub> − max z</sup>`, `${sum('j', '')} e<sup>z<sub>j</sub> − max z</sup>`)}`,
          sub: (n) => `${frac(n(sm.exp[hd.pred]), n(sm.sum))}, &nbsp; max z = ${n(sm.max)}`, res: `${v('p')}(${pred}) = ${pct(sm.p[hd.pred])}`,
          note: 'вычитание max z не меняет результат, но защищает exp от переполнения',
          code: code(`${P.prd}:predict`, 'probs = torch.softmax(model(x.to(device)), 1).cpu().numpy()') },
        { t: 'formula', label: 'сглаженная цель (label smoothing, ε = 0.05)', gen: `${v('q', 'c')} = (1 − ε)·[${v('c')} = ${v('y')}] + ${frac('ε', v('K'))}`, sub: (n) => `${v('q', 'y')} = 0.95 + ${frac(n(L.eps), n(L.K))}, &nbsp; остальные ${frac(n(L.eps), n(L.K))}`, res: `${v('q', 'y')} = ${L.q_true}, &nbsp; ${v('q', 'c≠y')} = ${L.q_other}`,
          note: 'сеть не стремится к 100%: меньше самоуверенности и переобучения',
          code: code(`${P.trn}:train_model`, 'loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)') },
        { t: 'formula', label: `потеря на этой картинке (верный класс ${classes[hd.true]})`, gen: `${v('L')} = − ${sum('c', '')} ${v('q', 'c')} log ${v('p', 'c')}`, sub: (n) => `−(${n(L.q_true)} · log ${n(L.p_true)} + ${n(L.q_other)} · ${sum('c≠y', '')} log ${v('p', 'c')})`, res: fmt(L.L),
          note: 'даже уверенный правильный ответ даёт L > 0 из-за сглаживания — минимум около 0.29, как в конце обучения',
          code: code(`${P.trn}:train_model`, 'loss = loss_fn(logits, yb)') },
      ] },

    { ch: 10, scene: 'train', title: 'Обучение: градиент идёт назад',
      lead: 'loss.backward() считает производную потери по каждому из 1.18 млн весов по цепному правилу — от выхода к входу. Начинается всё с очень простой формулы.',
      caption: 'Оранжевые частицы — градиент, текущий от выхода к входу.',
      refs: [`${P.trn}:train_model`],
      frags: [
        { t: 'formula', label: 'softmax + cross-entropy: производная по логиту', gen: `${frac('∂L', `∂${v('z', 'c')}`)} = ${v('p', 'c')} − ${v('q', 'c')}`, sub: (n) => `${n(L.p_true)} − ${n(L.q_true)}`, res: `${fmt(g.dz_true)} &nbsp;(верный класс)`,
          note: 'положительно — оценка чуть выше цели, её надо немного опустить',
          code: code(`${P.trn}:train_model`, 'loss.backward()') },
        { t: 'formula', label: `вес связи «признак ${g.j} → ${classes[hd.true]}»`, gen: `${frac('∂L', `∂${v('W', 'yj')}`)} = (${v('p', 'y')} − ${v('q', 'y')}) · ${v('g', 'j')}`, sub: (n) => `${n(g.dz_true)} × ${n(g.g_j)}`, res: fmt(g.dw),
          code: code(`${P.trn}:train_model`, 'loss.backward()') },
        { t: 'formula', label: 'ошибка уходит дальше назад', gen: `${frac('∂L', `∂${v('g', 'j')}`)} = ${sum('c', '')} ${v('W', 'cj')} (${v('p', 'c')} − ${v('q', 'c')})`, sub: (n) => `${sum('c', '8')} …`, res: `${fmt(g.dg)} → по ${frac('1', '64')} в каждую ячейку карты 8×8`,
          note: 'дальше то же цепное правило через BN, ReLU (градиент 0 там, где a = 0), max-pool (только в максимум) и свёртки',
          code: code(`${P.trn}:train_model`, 'opt.zero_grad()', 'loss.backward()') },
      ] },

    { ch: 10, scene: 'train', title: 'Обучение: шаг AdamW и расписание OneCycle',
      lead: `${tr.epochs} эпох по ${tr.steps} шагов, батч ${tr.batch}. На каждом шаге: прямой проход, loss, backward, шаг оптимизатора, шаг расписания.`,
      caption: 'Над сетью — кривые обучения: loss (оранжевая) и точность train (зелёная) по эпохам.',
      refs: [`${P.trn}:train_model`, `${P.trn}:random_flip`],
      frags: [
        { t: 'formula', label: 'AdamW, первый шаг для этого веса', gen: `${v('w')} ← ${v('w')} (1 − ηλ) − η ${frac(v('m̂'), `${sqrt(v('v̂'))} + ε`)}, &nbsp; ${v('m̂')} = ${frac(v('m'), '1 − β<sub>1</sub><sup>t</sup>')}, ${v('v̂')} = ${frac(v('v'), '1 − β<sub>2</sub><sup>t</sup>')}`,
          sub: (n) => `${n(g.w_old)}·(1 − ${n(g.lr0)}·${n(g.wd)}) − ${n(g.lr0)} · ${frac(n(g.dw), `|${n(g.dw)}| + 10<sup>−8</sup>`)}`, res: fmt(g.w_new),
          note: 'm и v — скользящие средние градиента и его квадрата (β₁ = 0.9, β₂ = 0.999); на первом шаге m̂/√v̂ = ±1. λ — weight decay',
          code: code(`${P.trn}:train_model`, 'opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)', 'opt.step()') },
        { t: 'formula', label: 'шагов обучения', gen: `⌈${frac(v('N', 'train'), 'batch')}⌉ × epochs`, sub: (n) => `⌈${frac(n(tr.n), n(tr.batch))}⌉ × ${n(tr.epochs)}`, res: fmt(tr.total_steps),
          code: code(`${P.trn}:train_model`, 'steps_per_epoch = max((len(x) + bs - 1) // bs, min_steps)') },
        { t: 'formula', label: 'OneCycle: скорость обучения η', gen: `${frac(v('η', 'max'), '25')} ↗ ${v('η', 'max')} (30% шагов) ↘ cos до ${frac(v('η', 'max'), '25·10⁴')}`, sub: (n) => `${n(tr.lr0)} ↗ ${n(tr.lr_max)} на шаге ${n(tr.peak)} ↘ ${n(tr.lr_end)}`, res: 'разгон, потом плавное торможение',
          code: code(`${P.trn}:train_model`, 'sched = torch.optim.lr_scheduler.OneCycleLR(', 'sched.step()') },
        { t: 'formula', label: 'что получилось', gen: `${v('L')}: эпоха 1 → ${H.epochs}, &nbsp; точность train`, sub: (n) => `${n(H.loss[0])} → ${n(H.loss[H.loss.length - 1])}, &nbsp; ${pct(H.train_acc[0])} → ${pct(H.train_acc[H.train_acc.length - 1])}`, res: `≈ ${Math.round(H.seconds.reduce((a, b) => a + b) / 60)} мин на GPU Mac (MPS)`,
          note: 'случайные отражения батча (random_flip) — ещё одна аугментация прямо во время обучения',
          code: code(`${P.trn}:random_flip`, 'torch.flip(x, dims=[3])') },
      ] },

    { ch: 11, scene: 'predict', title: 'Предсказание и проверка',
      lead: 'predict.py загружает модель из learnings.zip, делает тот же preprocess и берёт класс с наибольшей вероятностью.',
      caption: 'Зелёные частицы — прямой проход. Подсвечен предсказанный класс.',
      refs: [`${P.prd}:predict`, `${P.prd}:evaluate_dir`, `${P.store}:load_model`, `${P.lrn}:sha1`],
      frags: [
        { t: 'formula', label: 'класс и уверенность', gen: `${v('ŷ')} = argmax<sub>c</sub> ${v('p', 'c')}, &nbsp; conf = max<sub>c</sub> ${v('p', 'c')}`, sub: (n) => `max(${sm.p.map((x) => n(x, 3)).join(', ')})`,
          res: `${pred} (${pct(sm.p[hd.pred], 1)}) — ${hd.pred === hd.true ? '<span class="ok">верно</span>' : `<span class="bad">ошибка, на самом деле ${classes[hd.true]}</span>`}`,
          code: code(`${P.prd}:predict`, 'return probs.argmax(1), probs.max(1)') },
        { t: 'formula', id: 'acc', label: 'точность на всей validation', gen: `acc = ${frac('верных', 'всего')}`, sub: (n) => `${frac(n(Math.round(H.val_acc * H.val_images)), n(H.val_images))}`, res: `${pct(H.val_acc)} &nbsp; (требование: > 90%)`,
          note: 'ниже — пересчёт прямо сейчас по картинкам из learnings.zip',
          code: code(`${P.prd}:evaluate_dir`, 'print(f"Accuracy: {correct}/{total}') },
        { t: 'table', id: 'accTable', html: '<p class="text" style="margin:0">Считаю точность по классам…</p>' },
        { t: 'formula', label: 'подпись learnings.zip', gen: 'signature.txt = sha1(learnings.zip)', sub: () => 'shasum learnings.zip | diff - signature.txt', res: 'пустой вывод = совпало',
          note: 'любое изменение архива (даже переобучение с тем же seed на другом GPU) меняет подпись',
          code: code(`${P.lrn}:sha1`, 'h = hashlib.sha1()') },
      ] },
  ];
}

/* ---------- fragments ---------- */

function renderFrag(f) {
  const div = document.createElement('div');
  div.className = 'frag';
  if (f.t === 'formula') {
    let i = 0;
    const n = (x, d) => `<span class="n" style="--i:${i++}">${fmt(x, d)}</span>`;
    const where = f.code ? `${f.code.ref.split(':')[0].split('/').pop()} · ${f.code.ref.split(':')[1] || ''}` : '';
    div.innerHTML = `<div class="formula"><div class="label">${f.label}</div><div class="where">${where}</div>
      <div class="math"><span class="gen">${f.gen}</span>${f.sub ? `<span class="sub">= ${f.sub(n)}</span>` : ''}${f.res !== undefined ? `<span class="res">= <b>${f.res}</b></span>` : ''}</div>
      ${f.note ? `<div class="note">${f.note}</div>` : ''}</div>`;
  } else if (f.t === 'images') {
    div.innerHTML = `<div class="thumbs">${f.items.map(([src, cap]) => `<figure><img src="${src}" alt="${cap}"><figcaption>${cap}</figcaption></figure>`).join('')}</div>`;
  } else {
    div.className += ' textcard';
    div.innerHTML = f.html;
  }
  if (f.id) div.dataset.id = f.id;
  return div;
}

function play(div, f) {
  div.classList.add('on');
  if (f.t !== 'formula') return 600;
  const card = div.querySelector('.formula');
  if (INSTANT) { card.classList.add('subst', 'result'); return 0; }
  const nums = card.querySelectorAll('.n').length;
  const t1 = 700, t2 = t1 + 450 + nums * 90;
  setTimeout(() => card.classList.add('subst'), t1);
  setTimeout(() => card.classList.add('result'), t2);
  return t2 + 800;
}

/* ---------- code panel ---------- */

const codeCache = {};
const KW = new Set(['def', 'class', 'return', 'if', 'else', 'elif', 'for', 'in', 'while', 'import', 'from', 'as', 'not', 'and', 'or',
  'None', 'True', 'False', 'raise', 'try', 'except', 'with', 'lambda', 'yield', 'break', 'continue', 'pass', 'is']);
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function highlight(line) {
  const re = /(#.*$)|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;
  let out = '', last = 0, m, prev = '';
  while ((m = re.exec(line))) {
    out += esc(line.slice(last, m.index));
    const [tok] = m;
    if (m[1]) out += `<span class="tok-c">${esc(tok)}</span>`;
    else if (m[2]) out += `<span class="tok-s">${esc(tok)}</span>`;
    else if (m[3]) out += `<span class="tok-n">${tok}</span>`;
    else if (KW.has(tok)) out += `<span class="tok-k">${tok}</span>`;
    else if (tok === 'self') out += `<span class="tok-self">${tok}</span>`;
    else if (prev === 'def' || prev === 'class') out += `<span class="tok-f">${tok}</span>`;
    else out += tok;
    if (m[4]) prev = tok;
    last = m.index + tok.length;
  }
  return out + esc(line.slice(last));
}

async function fetchCode(ref) {
  if (!codeCache[ref]) codeCache[ref] = (await fetch(`/api/code?ref=${encodeURIComponent(ref)}`)).json();
  return codeCache[ref];
}
const refLabel = (r) => { const [p, q] = r.split(':'); return q || p.split('/').pop(); };

function refButton(card, ref) {
  let b = [...card.querySelectorAll('.ref')].find((x) => x.dataset.ref === ref);
  if (!b) {
    b = document.createElement('button');
    b.className = 'ref';
    b.dataset.ref = ref;
    b.title = ref;
    b.textContent = refLabel(ref);
    b.addEventListener('click', () => showCode(card, ref));
    card.querySelector('.code-head').appendChild(b);
  }
  return b;
}

async function showCode(card, ref, pats = []) {
  const token = (card.dataset.token = String(Math.random()));
  refButton(card, ref);
  card.querySelectorAll('.ref').forEach((b) => b.classList.toggle('on', b.dataset.ref === ref));
  const body = card.querySelector('.code-body');
  const c = await fetchCode(ref);
  if (card.dataset.token !== token) return;
  if (c.error) { body.innerHTML = `<p style="padding:12px">${esc(c.error)}</p>`; return; }
  const inFn = (n) => n >= c.start && n <= c.end;
  const hit = (l, n) => inFn(n) && pats.some((p) => l.includes(p));
  body.innerHTML = `<div class="code-path"><span>${c.path}:${c.start}–${c.end}</span>
    <a href="code.html?ref=${encodeURIComponent(ref)}" target="_blank">открыть модуль ↗</a></div>
    <pre class="code">${c.lines.map((l, i) => `<span class="ln${inFn(i + 1) ? ' fn' : ' out'}${hit(l, i + 1) ? ' hl' : ''}"><i>${i + 1}</i>${highlight(l)}</span>`).join('')}</pre>`;
  const pre = body.querySelector('pre');
  const anchor = pre.querySelector('.hl') || pre.querySelector('.fn');
  if (anchor) pre.scrollTop = Math.max(0, anchor.offsetTop - pre.clientHeight / 3);
}

function codeCard(refs) {
  const card = document.createElement('div');
  card.className = 'code-card';
  card.innerHTML = '<div class="code-head"><h3>В коде</h3></div><div class="code-body"></div>';
  refs.forEach((r) => refButton(card, r));
  showCode(card, refs[0]);
  return card;
}

/* ---------- live accuracy (prediction chapter) ---------- */

async function pollAccuracy() {
  const box = document.querySelector('[data-id="accTable"]');
  if (!box) return;
  const a = await (await fetch('/api/accuracy')).json();
  if (a.state === 'running' || a.state === 'idle') {
    box.innerHTML = `<p style="margin:0">Считаю точность по классам… ${a.done || 0} / ${a.total || '?'}</p>`;
    setTimeout(pollAccuracy, 800);
    return;
  }
  if (a.state === 'failed') { box.innerHTML = `<p class="bad" style="margin:0">${esc(a.error)}</p>`; return; }
  const rows = Object.entries(a.per_class).map(([c, [ok, n]]) =>
    `<tr class="${c === state.data.example.cls ? 'me' : ''}"><td>${c}</td><td>${ok}/${n}</td><td class="${ok === n ? 'ok' : ''}">${pct(ok / n)}</td></tr>`).join('');
  box.innerHTML = `<table class="tbl"><tr><th>класс</th><th>верно</th><th>точность</th></tr>${rows}
    <tr><td><b>всего</b></td><td>${a.correct}/${a.total}</td><td class="ok">${pct(a.acc)}</td></tr></table>`;
}

/* ---------- player ---------- */

const state = { data: null, slides: [], i: 0, step: 0, frags: [], playing: false, timer: null, card: null, active: null };

function chapters() {
  const nav = $('chapters');
  nav.innerHTML = CH.map((c, i) => `<button data-ch="${i}">${c}</button>`).join('');
  nav.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    const idx = state.slides.findIndex((s) => s.ch === +b.dataset.ch);
    if (idx >= 0) go(idx);
  }));
}

function updateChrome() {
  const s = state.slides[state.i];
  $('chapters').querySelectorAll('button').forEach((b) => {
    const ch = +b.dataset.ch;
    b.classList.toggle('on', ch === s.ch);
    b.classList.toggle('past', ch < s.ch);
  });
  const total = state.slides.length;
  const within = state.frags.length ? state.step / state.frags.length : 1;
  $('progress').style.width = `${(100 * (state.i + within)) / total}%`;
  $('count').textContent = `${state.i + 1} / ${total}`;
  history.replaceState(null, '', `${location.search}#${state.i + 1}`);
}

function go(i, revealAll = INSTANT) {
  clearTimeout(state.timer);
  state.i = Math.max(0, Math.min(state.slides.length - 1, i));
  state.step = 0;
  const s = state.slides[state.i];
  const stage = $('stage');
  stage.innerHTML = '';
  stage.scrollTop = 0;
  const slide = document.createElement('section');
  slide.className = 'slide enter';
  slide.innerHTML = `<div class="kicker">${CH[s.ch]} · шаг ${state.i + 1}</div><h1>${s.title}</h1><p class="lead">${s.lead}</p>`;
  stage.appendChild(slide);
  const card = codeCard(s.refs);
  $('codeDock').innerHTML = '';
  $('codeDock').appendChild(card);
  state.card = card;
  state.active = null;
  $('caption').textContent = s.caption || '';
  state.frags = s.frags.map((f, k) => {
    const div = renderFrag(f);
    slide.appendChild(div);
    if (f.code) {
      div.addEventListener('mouseenter', () => { div.classList.add('hover'); showCode(card, f.code.ref, f.code.pats); });
      div.addEventListener('mouseleave', () => {
        div.classList.remove('hover');
        if (state.active) showCode(card, state.active.ref, state.active.pats);
      });
    }
    div.addEventListener('click', () => { if (div.classList.contains('on') && window.SCENE) SCENE.step(s.scene, f, k); });
    return { div, f };
  });
  if (window.SCENE) SCENE.show(s.scene, state.data);
  if (revealAll) while (state.step < state.frags.length) next(true);
  updateChrome();
  if (state.playing) schedule(1400);
}

function next(silent) {
  if (state.step < state.frags.length) {
    const { div, f } = state.frags[state.step++];
    const wait = play(div, f);
    state.frags.forEach((x) => x.div.classList.toggle('current', x.div === div));
    if (f.code) { state.active = f.code; showCode(state.card, f.code.ref, f.code.pats); }
    if (f.id === 'accTable') pollAccuracy();
    if (window.SCENE) SCENE.step(state.slides[state.i].scene, f, state.step - 1);
    if (!silent) { div.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); updateChrome(); }
    return wait;
  }
  if (state.i < state.slides.length - 1) { go(state.i + 1); return 1400; }
  setPlaying(false);
  return 0;
}

function schedule(ms) {
  clearTimeout(state.timer);
  state.timer = setTimeout(() => {
    if (!state.playing) return;
    const wait = next();
    schedule(Math.max(wait, 900) + 1100);
  }, ms);
}

function setPlaying(on) {
  state.playing = on;
  $('play').textContent = on ? '❚❚ Пауза' : '▶ Play';
  if (on) schedule(300); else clearTimeout(state.timer);
}

function reload(cls, index) {
  const q = new URLSearchParams({ cls, index });
  location.href = `${location.pathname}?${q}#${state.i + 1}`;
}

async function init() {
  chapters();
  const q = new URLSearchParams();
  if (params.get('cls')) q.set('cls', params.get('cls'));
  if (params.get('index')) q.set('index', params.get('index'));
  const data = await (await fetch(`/api/tour?${q}`)).json();
  if (data.error) { $('loading').textContent = data.error; return; }
  state.data = data;
  state.slides = buildSlides(data);
  const ex = data.example;
  $('topo').textContent = `CNN · ${fmt(data.arch.total)} параметров · ${ex.cls}/${ex.file}`;
  $('cls').innerHTML = Object.keys(data.overview.examples).map((c) => `<option${c === ex.cls ? ' selected' : ''}>${c}</option>`).join('');
  $('idx').textContent = `${ex.index + 1}/${ex.count}`;
  $('cls').addEventListener('change', () => reload($('cls').value, 0));
  $('idxPrev').addEventListener('click', () => reload(ex.cls, (ex.index - 1 + ex.count) % ex.count));
  $('idxNext').addEventListener('click', () => reload(ex.cls, (ex.index + 1) % ex.count));
  if (window.SCENE) await SCENE.load(data);
  $('loading').classList.add('off');
  if (INSTANT) document.body.classList.add('instant');
  $('prev').addEventListener('click', () => go(state.i - 1, true));
  $('next').addEventListener('click', () => next());
  $('play').addEventListener('click', () => setPlaying(!state.playing));
  $('full').addEventListener('click', () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()));
  $('codeToggle').addEventListener('click', () => { document.body.classList.toggle('nocode'); if (window.SCENE) SCENE.resize(); });
  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT') return;
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'Enter') { e.preventDefault(); next(); }
    else if (e.key === 'ArrowLeft') go(state.i - 1, true);
    else if (e.key.toLowerCase() === 'p') setPlaying(!state.playing);
    else if (e.key.toLowerCase() === 'f') $('full').click();
    else if (e.key.toLowerCase() === 'c') $('codeToggle').click();
    else if (e.key === 'Home') go(0);
  });
  go(+(params.get('slide') || location.hash.slice(1) || 1) - 1);
  if (params.has('autoplay')) setPlaying(true);
  document.body.dataset.ready = '1';
}

init();
