import test from "node:test";
import assert from "node:assert/strict";
import { resolveOrbitQuality } from "../src/orbitQuality.js";

test("the Retina homepage and external 4K monitor use the native 2160p render", () => {
  assert.equal(resolveOrbitQuality(1434,788,2), 2160);
  assert.equal(resolveOrbitQuality(3840,2160,1), 2160);
  assert.equal(resolveOrbitQuality(1920,1080,1), 1080);
  assert.equal(resolveOrbitQuality(1440,900,1), 1080);
});
test("use the smaller phone crop and respect data saver on any display", () => {
  assert.equal(resolveOrbitQuality(390,844,1), 648);
  assert.equal(resolveOrbitQuality(390,844,3), 1080);
  assert.equal(resolveOrbitQuality(1434,788,2,true), 648);
});
