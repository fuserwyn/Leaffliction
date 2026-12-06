const statusLine = document.getElementById("statusLine");
const form = document.getElementById("uploadForm");
const fileInput = document.getElementById("fileInput");
const drop = document.querySelector(".drop");
const errorBox = document.getElementById("errorBox");
const loader = document.getElementById("loader");
const results = document.getElementById("results");
const predictBanner = document.getElementById("predictBanner");
const baseGrid = document.getElementById("baseGrid");
const transformGrid = document.getElementById("transformGrid");
const augGrid = document.getElementById("augGrid");
const distBlock = document.getElementById("distBlock");
const distCharts = document.getElementById("distCharts");
const runBtn = document.getElementById("runBtn");

function tile(src, caption) {
  const fig = document.createElement("figure");
  fig.className = "tile";
  fig.innerHTML = `<img src="${src}" alt="${caption}" loading="lazy" /><figcaption>${caption}</figcaption>`;
  return fig;
}

function fillGrid(el, map) {
  el.replaceChildren();
  Object.entries(map).forEach(([name, src], i) => {
    const t = tile(src, name);
    t.style.animationDelay = `${i * 0.04}s`;
    el.appendChild(t);
  });
}

function renderDistribution(plants) {
  distCharts.replaceChildren();
  if (!plants || !Object.keys(plants).length) {
    distBlock.hidden = true;
    return;
  }
  distBlock.hidden = false;
  for (const [plant, counts] of Object.entries(plants)) {
    const max = Math.max(...Object.values(counts), 1);
    const wrap = document.createElement("div");
    wrap.className = "chart";
    wrap.innerHTML = `<h4>${plant}</h4>`;
    const bars = document.createElement("div");
    bars.className = "bars";
    for (const [name, n] of Object.entries(counts)) {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span>${name}</span>
        <div class="bar-track"><div class="bar-fill" style="width:0%"></div></div>
        <span>${n}</span>`;
      bars.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bar-fill").style.width = `${(100 * n) / max}%`;
      });
    }
    wrap.appendChild(bars);
    distCharts.appendChild(wrap);
  }
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const bits = [];
    if (data.model.ready) {
      bits.push(`модель: ${data.model.classes.length} классов`);
    } else {
      bits.push("модель не подключена — predict будет без метки");
    }
    if (data.dataset.ready) {
      const n = Object.values(data.dataset.plants)
        .reduce((a, c) => a + Object.values(c).reduce((s, v) => s + v, 0), 0);
      bits.push(`датасет: ${n} картинок`);
      renderDistribution(data.dataset.plants);
    } else {
      bits.push("датасет не смонтирован");
    }
    statusLine.textContent = bits.join(" · ");
  } catch {
    statusLine.textContent = "Сервер статуса недоступен";
  }
}

["dragenter", "dragover"].forEach((ev) => {
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  });
});
["dragleave", "drop"].forEach((ev) => {
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
  });
});
drop.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files?.length) fileInput.files = files;
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.hidden = true;
  results.hidden = true;
  if (!fileInput.files?.length) {
    errorBox.hidden = false;
    errorBox.textContent = "Выбери изображение листа";
    return;
  }

  const body = new FormData();
  body.append("image", fileInput.files[0]);
  loader.hidden = false;
  runBtn.disabled = true;

  try {
    const res = await fetch("/api/analyze", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Ошибка анализа");

    if (data.prediction) {
      predictBanner.className = "predict-banner";
      const top = data.prediction.top
        .slice(0, 3)
        .map((t) => `${t.label} ${(t.confidence * 100).toFixed(1)}%`)
        .join(" · ");
      predictBanner.innerHTML = `
        <div>Class predicted</div>
        <strong>${data.prediction.label}</strong>
        <div class="meta">confidence ${(data.prediction.confidence * 100).toFixed(1)}% · ${top}</div>`;
    } else {
      predictBanner.className = "predict-banner muted";
      predictBanner.innerHTML = `
        <strong>Предсказание недоступно</strong>
        <div class="meta">Смонтируй learnings.zip через docker-compose volumes — тогда появится класс болезни.</div>`;
    }

    fillGrid(baseGrid, {
      Original: data.original,
      Mask: data.masked,
    });
    fillGrid(transformGrid, {
      ...data.transforms,
      "Color histogram": data.histogram,
    });
    fillGrid(augGrid, data.augmentations);
    results.hidden = false;
    results.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    errorBox.hidden = false;
    errorBox.textContent = err.message || String(err);
  } finally {
    loader.hidden = true;
    runBtn.disabled = false;
  }
});

loadStatus();
