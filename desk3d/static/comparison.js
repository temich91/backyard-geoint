export function createComparison(dialog) {
  const el = id => dialog.querySelector(`#${id}`);
  const query = el("compare-query"), candidate = el("compare-candidate"), slide = el("compare-slide");
  const thumbs = el("compare-thumbs"), previous = el("compare-prev"), next = el("compare-next");
  const message = el("compare-message"), source = el("compare-source");
  let matches = [], index = -1, revision = 0;
  let gesture;
  let wheelAt = -Infinity, turnAt = -Infinity, wheelDelta = 0;

  function note(text) {
    message.textContent = text;
    message.hidden = !text;
  }

  function show(position) {
    if (position === index) return;
    thumbs.children[index]?.removeAttribute("aria-current");
    index = position;
    thumbs.children[index].setAttribute("aria-current", "true");
    const match = matches[index];
    const rank = String(match.rank).padStart(2, "0");
    el("compare-rank").textContent = `Кандидат №${rank}`;
    el("compare-count").textContent = `${index + 1} / ${matches.length}`;
    el("compare-score").textContent = `Сходство ${match.similarity.toFixed(3)}`;
    source.hidden = !match.source;
    if (match.source) source.href = match.source;
    else source.removeAttribute("href");

    const token = ++revision;
    candidate.hidden = true;
    if (!match.photo) {
      candidate.removeAttribute("src");
      note("Снимок отсутствует в локальной базе.");
      return;
    }
    candidate.alt = `Снимок кандидата №${rank}`;
    candidate.src = match.photo;
    note("Загружаем снимок…");
    const isCurrent = () => token === revision && dialog.open;
    void candidate.decode().then(() => {
      if (!isCurrent()) return;
      candidate.hidden = false;
      note("");
    }, () => {
      if (isCurrent()) note("Не удалось загрузить снимок.");
    });
  }

  function thumbnail(match, position) {
    const rank = String(match.rank).padStart(2, "0");
    const button = document.createElement("button");
    button.className = "compare-thumb";
    button.type = "button";
    button.setAttribute("aria-label", `Кандидат №${rank}`);
    if (match.photo) {
      const image = document.createElement("img");
      image.alt = "";
      image.draggable = false;
      image.addEventListener("error", () => image.remove(), { once: true });
      image.src = match.photo;
      button.append(image);
    }
    const label = document.createElement("span");
    label.textContent = rank;
    button.append(label);
    button.addEventListener("click", () => show(position));
    return button;
  }

  function turn(direction) {
    if (matches.length > 1) show((index + direction + matches.length) % matches.length);
  }
  previous.addEventListener("click", () => turn(-1));
  next.addEventListener("click", () => turn(1));
  dialog.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey || matches.length < 2) return;
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    turn(event.key === "ArrowLeft" ? -1 : 1);
  });

  slide.addEventListener("wheel", event => {
    const { deltaX, deltaY, deltaMode, timeStamp } = event;
    const delta = Math.abs(deltaX) > Math.abs(deltaY) ? deltaX : deltaY;
    if (!delta || event.ctrlKey || matches.length < 2) return;
    event.preventDefault();
    if (timeStamp - wheelAt > 180) wheelDelta = 0;
    wheelAt = timeStamp;
    if (timeStamp - turnAt < 180) return;
    wheelDelta += delta * (deltaMode === 1 ? 16 : deltaMode === 2 ? slide.clientHeight : 1);
    if (Math.abs(wheelDelta) < 32) return;
    turn(Math.sign(wheelDelta));
    wheelDelta = 0;
    turnAt = timeStamp;
  }, { passive: false });

  slide.addEventListener("pointerdown", event => {
    if (matches.length < 2 || !event.isPrimary || event.button !== 0) return;
    gesture = { id: event.pointerId, x: event.clientX, y: event.clientY };
    slide.setPointerCapture(event.pointerId);
  });
  slide.addEventListener("pointerup", event => {
    if (gesture?.id !== event.pointerId) return;
    const dx = event.clientX - gesture.x, dy = event.clientY - gesture.y;
    gesture = undefined;
    if (Math.abs(dx) >= 36 && Math.abs(dx) > Math.abs(dy)) turn(dx < 0 ? 1 : -1);
  });
  slide.addEventListener("lostpointercapture", event => {
    if (gesture?.id === event.pointerId) gesture = undefined;
  });

  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    revision++;
    matches = [];
    gesture = undefined;
    thumbs.replaceChildren();
    query.removeAttribute("src");
    candidate.removeAttribute("src");
  });

  return {
    open(photo, candidates, selectedRank) {
      if (dialog.open || !candidates.length) return;
      matches = candidates;
      index = -1;
      wheelAt = turnAt = -Infinity;
      wheelDelta = 0;
      query.src = photo;
      thumbs.replaceChildren(...matches.map(thumbnail));
      const canTurn = matches.length > 1;
      previous.disabled = next.disabled = el("compare-hint").hidden = !canTurn;
      slide.classList.toggle("can-turn", canTurn);
      const selected = matches.findIndex(match => match.rank === selectedRank);
      const firstPhoto = matches.findIndex(match => match.photo);
      show(selected >= 0 ? selected : Math.max(0, firstPhoto));
      dialog.showModal();
    },
  };
}
