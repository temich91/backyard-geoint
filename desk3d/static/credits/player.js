import { credits } from "./config.js";
import { chapterStart, cueAt, duration } from "./timeline.mjs";

export function creditsPlayer({ showTour, redraw, restoreFocus, reducedMotion }) {
  const el = id => document.getElementById(id);
  const dialog = el("credits");
  const music = new Audio();
  music.preload = "none";
  music.loop = true;
  music.volume = credits.music.volume;
  if (credits.music.src) music.src = credits.music.src;
  const sound = el("film-sound"), play = el("film-play"), status = el("film-loading");
  sound.hidden = !credits.music.src;
  let reelPromise, reel, seconds = 0, previousTime, playing = false, author = -1;
  let visit = 0, soundEnabled = true;

  const chapters = credits.authors.map((person, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.title = person.name || person.caption;
    button.setAttribute("aria-label", `Автор ${i + 1}. ${button.title}`);
    button.addEventListener("click", () => {
      const wasFinished = seconds >= duration;
      seconds = chapterStart(i);
      previousTime = undefined;
      if (wasFinished) setPlaying(true);
      redraw();
    });
    el("film-chapters").append(button);
    return button;
  });

  function syncSound() {
    sound.setAttribute("aria-pressed", String(soundEnabled));
    if (!dialog.open || !credits.music.src || !playing || !soundEnabled || document.hidden) {
      music.pause();
      return;
    }
    music.play().catch(error => {
      if (error.name === "AbortError") return;
      soundEnabled = false;
      sound.setAttribute("aria-pressed", "false");
    });
  }

  function setPlaying(value) {
    playing = value;
    previousTime = undefined;
    play.textContent = playing ? "Пауза" : seconds >= duration ? "Сначала" : "Продолжить";
    syncSound();
    redraw();
  }

  function updateCaption() {
    const cue = cueAt(seconds);
    if (cue.author !== author) {
      author = cue.author;
      const person = credits.authors[author];
      el("author-name").textContent = person.name || person.caption;
      el("author-caption").textContent = person.name ? person.caption : "";
      chapters.forEach((button, i) => {
        if (i === author) button.setAttribute("aria-current", "step");
        else button.removeAttribute("aria-current");
      });
    }
    chapters.forEach((button, i) => button.style.setProperty("--played",
      String(i < author ? 1 : i === author ? cue.progress : 0)));
  }

  const tour = {
    render(renderer, aspect, now) {
      if (document.hidden) return false;
      if (playing && previousTime !== undefined) seconds = Math.min(duration, seconds + (now - previousTime) / 1000);
      previousTime = now;
      if (seconds >= duration && playing) setPlaying(false);
      updateCaption();
      reel(renderer, aspect, seconds, reducedMotion.matches);
      return playing;
    },
  };

  function prepare(searchPhotos = []) {
    if (!reelPromise) {
      const photos = credits.photos.length ? credits.photos : searchPhotos.length ? searchPhotos :
        fetch("/api/credits/photos").then(response => response.ok ? response.json() : []).catch(() => []);
      reelPromise = Promise.all([import("./reel.js"), photos]).then(([{ makeReel }, urls]) => {
        reel = makeReel(credits.authors, urls);
      }).catch(error => { reelPromise = undefined; throw error; });
    }
    return reelPromise;
  }

  async function open(searchPhotos) {
    if (dialog.open) return;
    const token = ++visit;
    seconds = 0;
    author = -1;
    if (music.readyState) music.currentTime = 0;
    status.textContent = "Готовим сцену…";
    status.hidden = !!reel;
    play.disabled = true;
    dialog.showModal();
    document.body.classList.add("showing-credits");
    updateCaption();
    setPlaying(true);
    try {
      await prepare(searchPhotos);
      if (visit !== token || !dialog.open) return;
      status.hidden = true;
      play.disabled = false;
      previousTime = undefined;
      showTour(tour);
    } catch {
      if (visit !== token || !dialog.open) return;
      status.hidden = false;
      status.textContent = "Не удалось загрузить титры. Вернитесь к столу и откройте их ещё раз.";
      setPlaying(false);
    }
  }

  play.addEventListener("click", () => {
    if (seconds >= duration) { seconds = 0; music.currentTime = 0; }
    setPlaying(!playing);
  });
  sound.addEventListener("click", () => { soundEnabled = !soundEnabled; syncSound(); });
  el("leave-credits").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => {
    visit++;
    playing = false;
    music.pause();
    showTour(null);
    document.body.classList.remove("showing-credits");
    restoreFocus();
  });
  document.addEventListener("visibilitychange", () => {
    if (!dialog.open) return;
    previousTime = undefined;
    syncSound();
    redraw();
  });
  return { open, prepare, close() { if (dialog.open) dialog.close(); } };
}
