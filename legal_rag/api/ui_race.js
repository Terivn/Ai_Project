/* Điều phối request UI theo kiểu "latest wins".
 *
 * Dùng chung cho ask/search: request mới làm request cũ mất hiệu lực, nên
 * response đến muộn không thể ghi đè kết quả mới. File này chạy được cả trong
 * browser (gắn vào globalThis.LegalRagUi) và Node (module.exports) để test
 * deterministic bằng deferred promise.
 */
(function (root) {
  "use strict";

  function createLatestRunner() {
    let seq = 0;

    function run(task, handlers) {
      const token = ++seq;
      const current = () => token === seq;
      const opts = handlers || {};
      return Promise.resolve()
        .then(task)
        .then(
          (value) => {
            if (current() && typeof opts.onResult === "function") {
              opts.onResult(value);
            }
          },
          (error) => {
            if (current() && typeof opts.onError === "function") {
              opts.onError(error);
            }
          }
        )
        .finally(() => {
          if (current() && typeof opts.onSettled === "function") {
            opts.onSettled();
          }
        });
    }

    run.invalidate = function () { seq += 1; };
    run.isCurrent = function (token) { return token === seq; };
    run.token = function () { return seq; };
    return run;
  }

  const api = { createLatestRunner };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.LegalRagUi = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
