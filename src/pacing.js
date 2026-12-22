// Decides how many time steps to run each frame.

export const BATCH_MS = 12;  // GPU time to spend per frame, leaving room to draw at 60 Hz
const MAX_BATCH = 400;

export const newPace = now => ({ last: now, owed: 0, budget: 1 });

// Whole steps due at time `now`. `perSecond` is how many steps a second playback wants;
// Infinity means as many as the GPU can take.
export function stepsDue(pace, now, perSecond) {
  // A frame's timestamp can be earlier than the reset that preceded it, so never go negative.
  const elapsed = Math.max(0, Math.min(now - pace.last, 100)) / 1000;
  pace.last = now;
  pace.owed = perSecond === Infinity ? pace.budget : Math.min(pace.owed + perSecond * elapsed, pace.budget);
  const count = Math.floor(pace.owed);
  pace.owed -= count;
  return count;
}

// Learn from a finished batch. Small batches say little unless they were already too slow.
export function adjust(pace, count, ms) {
  if (count < pace.budget / 2 && ms < BATCH_MS) return;
  // The + 1 matters: growing 1 by half and rounding down would stay at 1 for ever.
  const grown = count * 1.5 + 1, fitting = count * BATCH_MS / Math.max(ms, 1);
  pace.budget = Math.max(1, Math.min(MAX_BATCH, grown, fitting));
}
