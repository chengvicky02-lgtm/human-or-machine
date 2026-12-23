() => {
  const ink = "#292430";
  const muted = "#63536b";
  const axis = "#ae9ab4";
  const grid = "#e8dce9";
  const charts = new WeakMap();
  const observed = new Set();
  const resize = new ResizeObserver(entries => {
    for (const entry of entries) charts.get(entry.target)?.draw();
  });

  function pointTime(point) {
    return (point[0] + point[1]) / 2;
  }

  function mount(view) {
    const data = JSON.parse(view.dataset.chart);
    const kind = view.dataset.kind;
    const canvas = view.querySelector("canvas");
    const tooltip = view.querySelector(".chart-tooltip");
    const context = canvas.getContext("2d");
    const description = canvas.getAttribute("aria-label");
    let image;
    let scale;
    let hover;
    let keyboardPosition = 0;

    function draw() {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (width < 90 || height === 0) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      const area = {left: 40, right: width - 13, top: 12, bottom: height - 25};
      const {left, right, top, bottom} = area;
      const x = value => left + (right - left) * value / data.duration;
      const y = value => bottom - (bottom - top) * value;
      scale = {x, y, ...area};
      context.font = "11px Consolas, monospace";
      context.textBaseline = "middle";
      context.textAlign = "center";

      const ticks = width < 390 ? 3 : 5;
      for (let index = 0; index <= ticks; index++) {
        const time = data.duration * index / ticks;
        const position = x(time);
        line(position, top, position, bottom, grid);
        context.fillStyle = muted;
        context.textAlign = index === 0 ? "left" : index === ticks ? "right" : "center";
        context.fillText(time.toFixed(data.duration < 20 ? 1 : 0) + "s", position, bottom + 12);
      }
      line(left, bottom, right, bottom, axis);

      if (kind === "wave") {
        for (const value of [0, .5, 1]) line(left, y(value), right, y(value), grid);
        context.strokeStyle = "#8850a8";
        context.beginPath();
        data.peaks.forEach(([low, high], index) => {
          const at = left + (index + .5) * (right - left) / data.peaks.length;
          context.moveTo(at, y((1 + Math.max(-1, low)) / 2));
          context.lineTo(at, y((1 + Math.min(1, high)) / 2));
        });
        context.stroke();
        labels([[0, "-1"], [.5, "0"], [1, "+1"]], y, left);
      } else if (kind === "mel") {
        context.fillStyle = "#f2e8f1";
        context.fillRect(left, top, right - left, bottom - top);
        if (image?.naturalWidth) {
          context.imageSmoothingEnabled = false;
          context.drawImage(image, x(data.start), top, x(data.end) - x(data.start), bottom - top);
          context.imageSmoothingEnabled = true;
        }
        labels([[0, "0"], [.5, String(data.bands / 2)], [1, String(data.bands)]], y, left);
      } else {
        drawScores(x, y, left, right);
      }

      if (hover != null) {
        line(x(hover), top, x(hover), bottom, "#735180", [3, 3]);
      }
    }

    function line(x1, y1, x2, y2, color, dash = []) {
      context.beginPath();
      context.strokeStyle = color;
      context.setLineDash(dash);
      context.moveTo(x1, y1);
      context.lineTo(x2, y2);
      context.stroke();
      context.setLineDash([]);
    }

    function labels(values, y, left) {
      context.fillStyle = muted;
      context.textAlign = "right";
      for (const [position, caption] of values) context.fillText(caption, left - 5, y(position));
    }

    function drawScores(x, y, left, right) {
      const featured = data.series.find(series => series.id === data.active) || data.series[0];
      for (const value of [0, .25, .5, .75, 1]) line(left, y(value), right, y(value), grid);
      labels([[0, "0.0"], [.5, "0.5"], [1, "1.0"]], y, left);
      line(left, y(featured.threshold), right, y(featured.threshold), featured.color, [4, 4]);
      const sorted = [...data.series.filter(series => series !== featured), featured];
      for (const series of sorted) {
        context.globalAlpha = series === featured ? 1 : .36;
        context.strokeStyle = series.color;
        context.fillStyle = series.color;
        context.lineWidth = series === featured ? 2 : 1;
        context.beginPath();
        series.scores.forEach((score, index) => {
          const at = x(pointTime(data.windows[index]));
          const level = y(score);
          if (index === 0) context.moveTo(at, level);
          else context.lineTo(at, level);
        });
        context.stroke();
        series.scores.forEach((score, index) => {
          const at = x(pointTime(data.windows[index]));
          const level = y(score);
          context.beginPath();
          if (data.windows[index][2]) {
            context.moveTo(at, level - 5);
            context.lineTo(at + 5, level);
            context.lineTo(at, level + 5);
            context.lineTo(at - 5, level);
            context.closePath();
          } else context.arc(at, level, 3, 0, Math.PI * 2);
          context.fill();
        });
        context.globalAlpha = 1;
      }
      context.lineWidth = 1;
      context.fillStyle = featured.color;
      context.textAlign = "right";
      const position = Math.max(19, y(featured.threshold) - 8);
      context.fillText("Threshold " + featured.threshold.toFixed(3), right - 3, position);
    }

    function describe(time, relativeY = .5) {
      if (kind === "timeline") {
        const closest = data.windows.reduce((best, window, index) =>
          Math.abs(pointTime(window) - time) < Math.abs(pointTime(data.windows[best]) - time) ? index : best, 0);
        const [start, end, used] = data.windows[closest];
        const series = data.series.find(item => item.id === data.active) || data.series[0];
        return [pointTime(data.windows[closest]),
          series.name + " · " + start.toFixed(2) + "–" + end.toFixed(2) + " s · " +
          series.scores[closest].toFixed(4) + (used ? " · Used for track score" : "")];
      }
      if (kind === "mel") {
        if (time < data.start || time > data.end) return [time, "No displayed spectrogram at " + time.toFixed(2) + " s"];
        const band = Math.min(data.bands - 1, Math.max(0, Math.floor((1 - relativeY) * data.bands)));
        return [time, time.toFixed(2) + " s · Mel band " + band];
      }
      const index = Math.min(data.peaks.length - 1, Math.floor(time / data.duration * data.peaks.length));
      const [minimum, maximum] = data.peaks[index];
      return [time, time.toFixed(2) + " s · Amplitude " + minimum.toFixed(3) + " to " + maximum.toFixed(3)];
    }

    function show(time, yPosition, relativeY) {
      if (!scale) return;
      const [absoluteTime, label] = describe(time, relativeY);
      hover = absoluteTime;
      tooltip.textContent = label;
      tooltip.style.display = "block";
      tooltip.style.left = Math.max(2, Math.min(view.clientWidth - tooltip.offsetWidth - 2, scale.x(absoluteTime) + 7)) + "px";
      tooltip.style.top = Math.max(2, Math.min(view.clientHeight - tooltip.offsetHeight - 2, yPosition - 23)) + "px";
      canvas.setAttribute("aria-label", description + ". " + label);
      draw();
    }

    function clear() {
      hover = null;
      tooltip.style.display = "none";
      canvas.setAttribute("aria-label", description);
      draw();
    }

    canvas.addEventListener("pointermove", event => {
      if (!scale) return;
      const bounds = canvas.getBoundingClientRect();
      const {left, right, top, bottom} = scale;
      const time = Math.max(0, Math.min(1, (event.clientX - bounds.left - left) / (right - left))) * data.duration;
      show(time, event.clientY - bounds.top, (event.clientY - bounds.top - top) / (bottom - top));
    });
    canvas.addEventListener("pointerleave", clear);
    canvas.addEventListener("blur", clear);
    canvas.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        clear();
        return;
      }
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const count = kind === "timeline" ? data.windows.length : 21;
      if (event.key === "Home") keyboardPosition = 0;
      else if (event.key === "End") keyboardPosition = count - 1;
      else keyboardPosition = Math.min(count - 1, Math.max(0, keyboardPosition + (event.key === "ArrowRight" ? 1 : -1)));
      const time = kind === "timeline" ? pointTime(data.windows[keyboardPosition]) : data.duration * keyboardPosition / (count - 1);
      show(time, 32, .5);
    });

    if (kind === "mel") {
      image = new Image();
      image.onload = draw;
      image.src = data.image;
    }
    charts.set(view, {draw, select: id => { data.active = id; clear(); }});
    observed.add(view);
    resize.observe(view);
    draw();
  }

  function scan() {
    for (const view of observed) {
      if (!view.isConnected) {
        resize.unobserve(view);
        observed.delete(view);
      }
    }
    document.querySelectorAll(".chart-view[data-chart]").forEach(view => {
      if (!charts.has(view)) mount(view);
    });
    // Keep Gradio's own drop zone and playback. Narrow the file picker to supported types.
    document.querySelectorAll("#audio-source input[type=file]").forEach(input => {
      input.accept = ".mp3,.wav,.flac,audio/mpeg,audio/wav,audio/flac";
      input.setAttribute("aria-label", "Upload MP3, WAV, or FLAC audio");
    });
  }

  let frame;
  new MutationObserver(() => {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = null; scan(); });
  }).observe(document.body, {childList: true, subtree: true});
  scan();

  document.addEventListener("click", event => {
    const button = event.target.closest(".comparison-row[data-model]");
    if (!button) return;
    const result = button.closest(".score-result");
    const active = JSON.parse(result.dataset.records).find(row => row.id === button.dataset.model);
    if (!active) return;
    result.dataset.selected = active.id;
    result.querySelectorAll(".comparison-row").forEach(row => {
      row.setAttribute("aria-pressed", String(row === button));
    });
    result.querySelector(".score-number").textContent = active.score.toFixed(3);
    const chip = result.querySelector(".result-chip");
    chip.textContent = active.classification;
    chip.classList.toggle("generated", active.classification === "AI-generated");
    chip.classList.toggle("human", active.classification === "Human");
    const meter = result.querySelector(".score-meter");
    meter.style.setProperty("--score", (active.score * 100) + "%");
    meter.style.setProperty("--threshold", (active.threshold * 100) + "%");
    result.querySelector("[data-model-name]").textContent = active.name;
    result.querySelector("[data-threshold]").textContent = active.threshold.toFixed(6);
    document.querySelectorAll('.chart-view[data-kind="timeline"]').forEach(view => {
      charts.get(view)?.select(active.id);
    });
  });
}
