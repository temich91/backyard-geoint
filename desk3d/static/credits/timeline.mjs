export const authorCount = 4;
const shot = 3.6;
const orbit = 3 * shot;
const transfer = 2.2;
const chapter = orbit + transfer;
export const duration = chapter * authorCount - transfer;
export const chapterStart = author => author * chapter;

export function cueAt(seconds) {
  const time = Math.max(0, Math.min(seconds, duration));
  const author = Math.min(authorCount - 1, Math.floor(time / chapter));
  const local = Math.max(0, time - chapterStart(author));
  const progress = Math.min(1, local / orbit);
  return {
    author,
    frame: Math.min(2, Math.floor(local / shot)),
    progress,
    transfer: author === authorCount - 1 ? 0 : Math.max(0, (local - orbit) / transfer),
  };
}
