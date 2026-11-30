import assert from "node:assert/strict";
import test from "node:test";
import { deviceOnlyPortfolios, mergePortfolioChanges } from "./portfolio-sync.ts";
import { EMPTY_PORTFOLIOS, type Portfolio, type PortfolioHolding, type PortfoliosPayload } from "./portfolio-types.ts";

const version = "2026-11-30T12:00:00.000Z";
const holding: PortfolioHolding = { id: "apple", symbol: "AAPL", shares: 10, tradePrice: 150, createdAt: version };
const portfolio: Portfolio = { id: "core", name: "Core", holdings: [holding], createdAt: version, updatedAt: version };
const base: PortfoliosPayload = { portfolios: [portfolio], updatedAt: version };

test("a clean device accepts the synced portfolio without saving a starter", () => {
  assert.equal(mergePortfolioChanges(EMPTY_PORTFOLIOS, EMPTY_PORTFOLIOS, base), base);
});

test("combines independent changes made to one portfolio on different devices", () => {
  const local = { ...base, portfolios: [{ ...portfolio, holdings: [{ ...holding, shares: 12 }] }] };
  const remote = { ...base, portfolios: [{ ...portfolio, name: "Long term", holdings: [holding, { ...holding, id: "msft", symbol: "MSFT" }] }] };
  const merged = mergePortfolioChanges(base, local, remote);
  assert.equal(merged?.portfolios[0].name, "Long term");
  assert.deepEqual(merged?.portfolios[0].holdings.map(({ symbol, shares }) => [symbol, shares]), [["AAPL", 12], ["MSFT", 10]]);
});

test("a concurrent holding edit and deletion require resolution", () => {
  const local = { ...base, portfolios: [{ ...portfolio, holdings: [{ ...holding, shares: 12 }] }] };
  const remote = { ...base, portfolios: [{ ...portfolio, holdings: [] }] };
  assert.equal(mergePortfolioChanges(base, local, remote), null);
});

test("acknowledges an already saved retry without losing an edit made during the request", () => {
  const attempted = { ...base, portfolios: [{ ...portfolio, name: "Long term" }] };
  const remote = { ...attempted, updatedAt: "2026-11-30T12:01:00.000Z" };
  const local = { ...attempted, portfolios: [{ ...attempted.portfolios[0], holdings: [] }] };
  assert.equal(mergePortfolioChanges(base, attempted, remote), remote);
  assert.equal(mergePortfolioChanges(attempted, local, remote), local);
});

test("recovery offers only portfolios with device-only contents", () => {
  const different = { ...portfolio, holdings: [{ ...holding, shares: 15 }] };
  const newPortfolio = { ...portfolio, id: "ideas", name: "Ideas" };
  assert.deepEqual(deviceOnlyPortfolios({ ...base, portfolios: [different, newPortfolio] }, base), [different, newPortfolio]);
  assert.deepEqual(deviceOnlyPortfolios({ ...base, updatedAt: "2026-11-30T12:01:00.000Z" }, base), []);
});
