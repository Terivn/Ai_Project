/* Test deterministic cho cơ chế "latest wins" của UI ask/search.
 *
 * Chạy: node --test tests/test_ui_race.js
 * pytest gọi file này qua tests/test_ui_race.py (bỏ qua nếu máy không có node).
 */
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { createLatestRunner } = require("../legal_rag/api/ui_race.js");

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function flush() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

test("response cũ đến sau không ghi đè response mới", async () => {
  const latest = createLatestRunner();
  const results = [];
  const settled = [];
  const slow = deferred();
  const fast = deferred();

  latest(() => slow.promise, {
    onResult: (value) => results.push(`A:${value}`),
    onSettled: () => settled.push("A"),
  });
  latest(() => fast.promise, {
    onResult: (value) => results.push(`B:${value}`),
    onSettled: () => settled.push("B"),
  });

  fast.resolve("b");
  await flush();
  slow.resolve("a");
  await flush();

  assert.deepEqual(results, ["B:b"]);
  assert.deepEqual(settled, ["B"]);
});

test("lỗi cũ đến sau không thay lỗi/kết quả mới", async () => {
  const latest = createLatestRunner();
  const errors = [];
  const results = [];
  const slow = deferred();
  const fast = deferred();

  latest(() => slow.promise, {
    onResult: () => results.push("A"),
    onError: (err) => errors.push(`A:${err.message}`),
  });
  latest(() => fast.promise, {
    onResult: () => results.push("B"),
    onError: (err) => errors.push(`B:${err.message}`),
  });

  fast.resolve("b");
  await flush();
  slow.reject(new Error("timeout cũ"));
  await flush();

  assert.deepEqual(results, ["B"]);
  assert.deepEqual(errors, []);
});

test("request còn hiệu lực vẫn nhận lỗi và khôi phục nút đúng một lần", async () => {
  const latest = createLatestRunner();
  const errors = [];
  let settled = 0;
  const only = deferred();

  latest(() => only.promise, {
    onError: (err) => errors.push(err.message),
    onSettled: () => { settled += 1; },
  });
  only.reject(new Error("lỗi hiện tại"));
  await flush();

  assert.deepEqual(errors, ["lỗi hiện tại"]);
  assert.equal(settled, 1);
});

test("invalidate làm request đang chờ không còn quyền render", async () => {
  const latest = createLatestRunner();
  const results = [];
  let settled = 0;
  const pending = deferred();

  latest(() => pending.promise, {
    onResult: () => results.push("A"),
    onSettled: () => { settled += 1; },
  });
  latest.invalidate();
  pending.resolve("a");
  await flush();

  assert.deepEqual(results, []);
  assert.equal(settled, 0);
});
