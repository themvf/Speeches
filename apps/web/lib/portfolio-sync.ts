import { MAX_HOLDINGS, MAX_PORTFOLIOS } from "./portfolio-calculations.ts";
import type { Portfolio, PortfoliosPayload } from "./portfolio-types.ts";

function sameValue(left: unknown, right: unknown): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

function samePortfolio(left: Portfolio, right: Portfolio): boolean {
  return left.id === right.id && left.name === right.name && sameValue(left.holdings, right.holdings);
}

export function samePortfolios(left: PortfoliosPayload, right: PortfoliosPayload): boolean {
  return left.portfolios.length === right.portfolios.length &&
    left.portfolios.every((portfolio, index) => samePortfolio(portfolio, right.portfolios[index]));
}

function mergeRows<T extends { id: string }>(
  base: T[], local: T[], remote: T[], equal: (left: T, right: T) => boolean,
  mergeChanged?: (base: T, local: T, remote: T) => T | null,
): T[] | null {
  const baseById = new Map(base.map((row) => [row.id, row]));
  const localById = new Map(local.map((row) => [row.id, row]));
  const remoteById = new Map(remote.map((row) => [row.id, row]));
  const merged: T[] = [];
  const same = (left?: T, right?: T) => left === right || (left && right && equal(left, right));

  for (const id of new Set([...remoteById.keys(), ...localById.keys()])) {
    const previous = baseById.get(id);
    const device = localById.get(id);
    const shared = remoteById.get(id);
    if (same(device, previous)) {
      if (shared) merged.push(shared);
    } else if (same(shared, previous) || same(device, shared)) {
      if (device) merged.push(device);
    } else {
      const combined = previous && device && shared && mergeChanged?.(previous, device, shared);
      if (!combined) return null;
      merged.push(combined);
    }
  }
  return merged;
}

export function mergePortfolioChanges(base: PortfoliosPayload, local: PortfoliosPayload, remote: PortfoliosPayload): PortfoliosPayload | null {
  if (samePortfolios(local, remote) || samePortfolios(local, base)) return remote;
  if (samePortfolios(base, remote)) return local;

  const portfolios = mergeRows(base.portfolios, local.portfolios, remote.portfolios, samePortfolio, (previous, device, shared) => {
    if (device.name !== previous.name && shared.name !== previous.name && device.name !== shared.name) return null;
    const holdings = mergeRows(previous.holdings, device.holdings, shared.holdings, sameValue);
    if (!holdings || holdings.length > MAX_HOLDINGS) return null;
    return { ...shared, name: device.name === previous.name ? shared.name : device.name, holdings, updatedAt: local.updatedAt };
  });
  return portfolios && portfolios.length <= MAX_PORTFOLIOS ? { portfolios, updatedAt: local.updatedAt } : null;
}

export function deviceOnlyPortfolios(device: PortfoliosPayload, shared: PortfoliosPayload): Portfolio[] {
  return device.portfolios.filter((portfolio) => !shared.portfolios.some((row) => samePortfolio(portfolio, row)));
}
