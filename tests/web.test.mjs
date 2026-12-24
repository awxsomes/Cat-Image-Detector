// Pure-maths parity with Python. No browser needed: node --test tests/
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { handFeatures, Model, Decider } from "../web/catmeme.js";

const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const fixtures = read("./fixtures.json");
const model = new Model(read("../web/model.json"));
const worst = (a, b) => {
  assert.equal(a.length, b.length);
  return Math.max(...Array.from(a, (v, i) => Math.abs(v - b[i])));
};

test("hand features match common.py", () => {
  for (const h of fixtures.hands) {
    const got = handFeatures(h.points.map(([x, y, z]) => ({ x, y, z })), h.isLeft, h.aspect);
    assert.ok(worst(got, h.features) < 1e-4, `off by ${worst(got, h.features)}`);
  }
});

test("probabilities match classifier.py", () => {
  for (const p of fixtures.predictions) {
    const got = model.predict(p.features);
    assert.ok(worst(got, p.probs) < 1e-4, `off by ${worst(got, p.probs)}`);
  }
});

test("smoothing and switching match decider.py", () => {
  const decider = new Decider(model);
  assert.deepEqual(fixtures.decider.probs.map((p) => decider.update(p)), fixtures.decider.shown);
  assert.ok(new Set(fixtures.decider.shown).size >= 4, "the replay should visit several cats");
});
