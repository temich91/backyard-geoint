import { test } from "node:test";
import assert from "node:assert/strict";
import { authorCount, chapterStart, cueAt, duration } from "../static/credits/timeline.mjs";

test("each author has three ordered poses during the orbit and holds the final pose during transfer", () => {
  for (let i = 0; i < authorCount; i++) {
    const start = chapterStart(i);
    assert.deepEqual(cueAt(start), { author: i, frame: 0, progress: 0, transfer: 0 });
    assert.deepEqual([1, 5, 9].map(t => cueAt(start + t).frame), [0, 1, 2]);
    if (i + 1 < authorCount) {
      const crossing = cueAt(chapterStart(i + 1) - 1);
      assert.equal(crossing.author, i);
      assert.equal(crossing.frame, 2);
      assert.equal(crossing.progress, 1);
      assert.ok(crossing.transfer > 0 && crossing.transfer < 1);
    }
  }
});

test("replay starts on the first author and the film finishes on the table drawing", () => {
  assert.deepEqual(cueAt(-5), cueAt(0));
  const end = cueAt(duration + 10);
  assert.equal(end.author, 3);
  assert.equal(end.frame, 2);
  assert.ok(end.progress > .9999);
  assert.equal(end.transfer, 0);
});
