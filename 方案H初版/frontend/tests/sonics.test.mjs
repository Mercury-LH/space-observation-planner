import test from "node:test";
import assert from "node:assert/strict";
import { soundFor, playCue, hoverCue } from "../src/sonics.js";

function fixture() {
  const tones = [];
  const gain = () => ({
    setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {},
  });
  const connect = next => next;
  return {
    tones, currentTime: 9,
    createGain() { return { gain: gain(), connect }; },
    createOscillator() {
      const tone = { frequency: gain(), connect, start(at) { this.at = at; }, stop(end) { this.end = end; } };
      tone.frequency.exponentialRampToValueAtTime = value => { tone.hz = value; };
      tones.push(tone);
      return tone;
    },
  };
}

test("all three entry chimes are distinct and every oscillator stops", () => {
  const voices = ["run", "configure", "results"].map(action => {
    const ctx = fixture();
    playCue(ctx, {}, action);
    assert.ok(ctx.tones.length > 1);
    for (const { at, end, hz } of ctx.tones) {
      assert.ok(at >= ctx.currentTime && end > at && end < ctx.currentTime + 1.2);
      assert.ok(hz > 0 && hz < 4400);
    }
    const hover = fixture();
    playCue(hover, {}, hoverCue[action]);
    assert.ok(hover.tones.every(tone => tone.end - tone.at < .2));
    return ctx.tones[0].hz;
  });
  assert.equal(new Set(voices).size, voices.length);
});

test("disabling a control or toggling mute does not trigger a normal click tone", () => {
  const control = key => ({ matches: selectors => selectors.includes(key) });
  assert.equal(soundFor(control(":disabled")), null);
  assert.equal(soundFor(control("[data-muted-control]")), null);
  assert.equal(soundFor(control("[download]")), "download");
  assert.equal(soundFor(control("button[type=submit]")), "save");
});
