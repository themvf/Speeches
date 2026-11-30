"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { MAX_HOLDINGS, MAX_PORTFOLIOS, normalizePortfoliosPayload } from "@/lib/portfolio-calculations";
import { deviceOnlyPortfolios, mergePortfolioChanges, samePortfolios } from "@/lib/portfolio-sync";
import { EMPTY_PORTFOLIOS, type Portfolio, type PortfolioHolding, type PortfoliosPayload } from "@/lib/portfolio-types";

const STORAGE_KEY = "policy_hub_portfolios_v3";
const DEVICE_KEY = `${STORAGE_KEY}:device`;
const SYNC_TOKEN_KEY = "policy_hub_portfolio_sync_token_v1";
const TOKEN_PATTERN = /^[A-Za-z0-9_-]{43}$/;
const SYNC_DELAY = 400;
const REFRESH_INTERVAL = 30_000;

type Workspace = {
  base: PortfoliosPayload;
  payload: PortfoliosPayload;
  importedDeviceVersion?: string;
};

const EMPTY_WORKSPACE: Workspace = { base: EMPTY_PORTFOLIOS, payload: EMPTY_PORTFOLIOS };

function id(prefix: string): string {
  return `${prefix}:${typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`}`;
}

function starterPortfolio(): Portfolio {
  const now = new Date().toISOString();
  return { id: id("portfolio"), name: "My Portfolio", holdings: [], createdAt: now, updatedAt: now };
}

function readLocal(key: string): unknown {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch { return null; }
}

function readWorkspace(key: string): Workspace | null {
  const saved = readLocal(key) as Partial<Workspace> | null;
  if (!saved?.base || !saved.payload) return null;
  return { ...saved, base: normalizePortfoliosPayload(saved.base), payload: normalizePortfoliosPayload(saved.payload) };
}

function pending(workspace: Workspace): boolean {
  return !samePortfolios(workspace.base, workspace.payload);
}

export function readPortfolioSyncToken(): string | null {
  const fragment = new URLSearchParams(window.location.hash.slice(1));
  const incoming = fragment.get("portfolio-sync");
  const validIncoming = incoming && TOKEN_PATTERN.test(incoming) ? incoming : null;
  try {
    if (validIncoming) {
      localStorage.setItem(SYNC_TOKEN_KEY, validIncoming);
      fragment.delete("portfolio-sync");
      const remaining = fragment.toString();
      const hash = remaining ? `#${remaining}` : "";
      window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${hash}`);
      return validIncoming;
    }
    const token = localStorage.getItem(SYNC_TOKEN_KEY);
    return token && TOKEN_PATTERN.test(token) ? token : null;
  } catch {
    return validIncoming;
  }
}

export function createPortfolioSyncToken(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const token = btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
  const payload = meaningfulDeviceCopy(readLocal(DEVICE_KEY) ?? readLocal("policy_hub_portfolios_v1"));
  if (payload.portfolios.length) {
    const draft: Workspace = { base: EMPTY_PORTFOLIOS, payload };
    localStorage.setItem(`${STORAGE_KEY}:${token}`, JSON.stringify(draft));
  }
  localStorage.setItem(SYNC_TOKEN_KEY, token);
  return token;
}

function meaningfulDeviceCopy(value: unknown): PortfoliosPayload {
  const payload = normalizePortfoliosPayload(value);
  return { ...payload, portfolios: payload.portfolios.filter((portfolio) =>
    portfolio.name !== "My Portfolio" || portfolio.holdings.length > 0 || portfolio.updatedAt !== portfolio.createdAt) };
}

export function usePortfolios(syncToken: string | null) {
  const key = syncToken ? `${STORAGE_KEY}:${syncToken}` : DEVICE_KEY;
  const [starter] = useState(starterPortfolio);
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const latest = useRef<Workspace | null>(null);
  const [deviceCopy, setDeviceCopy] = useState<PortfoliosPayload>(EMPTY_PORTFOLIOS);
  const [conflict, setConflict] = useState<PortfoliosPayload | null>(null);
  const conflictRef = useRef<PortfoliosPayload | null>(null);
  const requestSync = useRef<(delay: number) => void>(() => {});
  const [syncError, setSyncError] = useState("");
  const [storageError, setStorageError] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [checked, setChecked] = useState(false);

  const publish = useCallback((next: Workspace, persist = true) => {
    latest.current = next;
    if (persist) {
      try {
        localStorage.setItem(key, JSON.stringify(syncToken ? next : next.payload));
        setStorageError(false);
      } catch {
        setStorageError(true);
      }
    }
    setWorkspace(next);
  }, [key, syncToken]);

  const showConflict = useCallback((remote: PortfoliosPayload | null) => {
    conflictRef.current = remote;
    setConflict(remote);
  }, []);

  useEffect(() => {
    const savedDevice = !syncToken ? readLocal(DEVICE_KEY) ?? readLocal("policy_hub_portfolios_v1")
      : readLocal(`policy_hub_portfolios_v2:${syncToken}`);
    if (!syncToken) {
      publish({ base: EMPTY_PORTFOLIOS, payload: normalizePortfoliosPayload(savedDevice) }, false);
      return;
    }
    const local = meaningfulDeviceCopy(savedDevice);
    setDeviceCopy(local);
    const cached = readWorkspace(key);
    if (cached) publish(cached, false);

    const headers = { "Content-Type": "application/json", "X-Portfolio-Sync-Token": syncToken };
    let stopped = false;
    let running = false;
    let timer: number | undefined;

    function schedule(delay: number) {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => void sync(), delay);
    }

    async function sync(leaving = false) {
      if (stopped || running || conflictRef.current) return;
      window.clearTimeout(timer);
      const start = latest.current ?? EMPTY_WORKSPACE;
      const body = pending(start)
        ? JSON.stringify({ baseUpdatedAt: start.base.updatedAt, portfolios: start.payload.portfolios }) : undefined;
      if (leaving && (!body || new Blob([body]).size > 60 * 1024)) return;

      running = true;
      if (body) setSyncing(true);
      let received = false;
      try {
        const response = await fetch("/api/portfolios", {
          method: body ? "PUT" : "GET",
          headers,
          body,
          cache: "no-store",
          keepalive: leaving,
        });
        if (stopped) return;
        if (!response.ok && response.status !== 409) throw new Error("Portfolio sync is unavailable.");
        const result = await response.json();
        if (stopped) return;
        if (!Array.isArray(result?.data?.portfolios) || typeof result.data.updatedAt !== "string") {
          throw new Error("Portfolio sync is unavailable.");
        }
        const remote = normalizePortfoliosPayload(result.data);
        const current = latest.current ?? start;
        const base = body && (response.ok || samePortfolios(start.payload, remote)) ? start.payload : current.base;
        const merged = mergePortfolioChanges(base, current.payload, remote);
        if (!merged) {
          showConflict(remote);
        } else {
          let next: Workspace = { ...current, base: remote, payload: merged };
          if (local.portfolios.length && current.importedDeviceVersion !== local.updatedAt) {
            if (remote.updatedAt === EMPTY_PORTFOLIOS.updatedAt && !pending(next)) {
              next = { ...next, payload: local, importedDeviceVersion: local.updatedAt };
            } else if (!deviceOnlyPortfolios(local, remote).length) {
              next.importedDeviceVersion = local.updatedAt;
            }
          }
          if (!latest.current || current.base.updatedAt !== remote.updatedAt || !samePortfolios(current.payload, next.payload)
            || current.importedDeviceVersion !== next.importedDeviceVersion) {
            publish(next);
          }
        }
        setSyncError("");
        setChecked(true);
        received = true;
      } catch {
        if (!stopped) setSyncError("Portfolio sync is unavailable.");
      } finally {
        running = false;
        if (!stopped) {
          if (body) setSyncing(false);
          if (received && latest.current && pending(latest.current) && !conflictRef.current) schedule(SYNC_DELAY);
        }
      }
    }

    requestSync.current = schedule;
    const refresh = () => { if (document.visibilityState === "visible") void sync(); };
    const onVisibility = () => { if (document.visibilityState === "visible") refresh(); else void sync(true); };
    const onPageHide = () => void sync(true);
    const interval = window.setInterval(refresh, REFRESH_INTERVAL);
    window.addEventListener("focus", refresh);
    window.addEventListener("online", refresh);
    window.addEventListener("pageshow", refresh);
    window.addEventListener("pagehide", onPageHide);
    document.addEventListener("visibilitychange", onVisibility);
    schedule(0);

    return () => {
      void sync(true);
      stopped = true;
      requestSync.current = () => {};
      window.clearTimeout(timer);
      window.clearInterval(interval);
      window.removeEventListener("focus", refresh);
      window.removeEventListener("online", refresh);
      window.removeEventListener("pageshow", refresh);
      window.removeEventListener("pagehide", onPageHide);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [key, publish, showConflict, syncToken]);

  const getPortfolios = useCallback((current: Workspace) => !current.payload.portfolios.length && current.payload.updatedAt === EMPTY_PORTFOLIOS.updatedAt
    ? [starter]
    : current.payload.portfolios, [starter]);

  const commit = useCallback((update: (current: Portfolio[]) => Portfolio[]) => {
    const current = latest.current;
    if (!current || conflictRef.current) return false;
    const previous = getPortfolios(current);
    const payload = normalizePortfoliosPayload({ portfolios: update(previous), updatedAt: new Date().toISOString() });
    if (samePortfolios({ ...current.payload, portfolios: previous }, payload)) return false;
    publish({ ...current, payload });
    requestSync.current(SYNC_DELAY);
    return true;
  }, [getPortfolios, publish]);

  let extraPortfolios: Portfolio[] = [];
  if (workspace && conflict) {
    const edits = { ...workspace.payload, portfolios: deviceOnlyPortfolios(workspace.payload, workspace.base) };
    extraPortfolios = deviceOnlyPortfolios(edits, conflict);
  } else if (workspace && workspace.importedDeviceVersion !== deviceCopy.updatedAt) {
    extraPortfolios = deviceOnlyPortfolios(deviceCopy, workspace.payload);
  }
  const canRecover = extraPortfolios.length > 0 &&
    extraPortfolios.length + (conflict ?? workspace?.payload ?? EMPTY_PORTFOLIOS).portfolios.length <= MAX_PORTFOLIOS;

  function recoverDevicePortfolios() {
    const current = latest.current;
    if (!current || !canRecover) return;
    const shared = conflictRef.current ?? current.payload;
    const updatedAt = new Date().toISOString();
    const copies = extraPortfolios.map((portfolio) => shared.portfolios.some((row) => row.id === portfolio.id)
      ? { ...portfolio, id: id("portfolio"), name: `${portfolio.name.slice(0, 66)} (device copy)`, updatedAt }
      : portfolio);
    publish({ ...current, base: conflictRef.current ?? current.base, payload: { portfolios: [...shared.portfolios, ...copies], updatedAt },
      importedDeviceVersion: conflictRef.current ? current.importedDeviceVersion : deviceCopy.updatedAt });
    showConflict(null);
    requestSync.current(0);
  }

  function acceptSyncedPortfolios() {
    const current = latest.current;
    const remote = conflictRef.current;
    if (!current || !remote) return;
    publish({ ...current, base: remote, payload: remote });
    showConflict(null);
    requestSync.current(0);
  }

  const createPortfolio = useCallback((name: string): string | null => {
    const clean = name.replace(/\s+/g, " ").trim().slice(0, 80);
    if (!clean) return null;
    const now = new Date().toISOString();
    const portfolio: Portfolio = { id: id("portfolio"), name: clean, holdings: [], createdAt: now, updatedAt: now };
    return commit((current) => current.length >= MAX_PORTFOLIOS ? current : [...current.filter((row) => row.id !== starter.id), portfolio])
      ? portfolio.id : null;
  }, [commit, starter.id]);

  const updatePortfolio = useCallback((portfolioId: string, transform: (portfolio: Portfolio) => Portfolio) => {
    const now = new Date().toISOString();
    commit((current) => current.map((portfolio) => portfolio.id === portfolioId ? { ...transform(portfolio), updatedAt: now } : portfolio));
  }, [commit]);

  const renamePortfolio = useCallback((portfolioId: string, name: string) => {
    const clean = name.replace(/\s+/g, " ").trim().slice(0, 80);
    if (clean) updatePortfolio(portfolioId, (portfolio) => ({ ...portfolio, name: clean }));
  }, [updatePortfolio]);

  const deletePortfolio = useCallback((portfolioId: string) => {
    commit((current) => current.filter((portfolio) => portfolio.id !== portfolioId));
  }, [commit]);

  const restorePortfolio = useCallback((portfolio: Portfolio, index: number) => {
    commit((current) => {
      if (current.length >= MAX_PORTFOLIOS || current.some((item) => item.id === portfolio.id)) return current;
      const next = [...current];
      next.splice(Math.max(0, Math.min(index, next.length)), 0, portfolio);
      return next;
    });
  }, [commit]);

  const addHolding = useCallback((portfolioId: string, input: Pick<PortfolioHolding, "symbol" | "shares" | "tradePrice" | "tradeDate">) => {
    const now = new Date().toISOString();
    updatePortfolio(portfolioId, (portfolio) => portfolio.holdings.length >= MAX_HOLDINGS ? portfolio : ({
      ...portfolio,
      holdings: [...portfolio.holdings, { ...input, id: id("holding"), createdAt: now }],
    }));
  }, [updatePortfolio]);

  const updateHolding = useCallback((portfolioId: string, holdingId: string, patch: Partial<Pick<PortfolioHolding, "shares" | "tradePrice" | "tradeDate">>) => {
    updatePortfolio(portfolioId, (portfolio) => ({
      ...portfolio,
      holdings: portfolio.holdings.map((holding) => holding.id === holdingId ? { ...holding, ...patch } : holding),
    }));
  }, [updatePortfolio]);

  const deleteHolding = useCallback((portfolioId: string, holdingId: string) => {
    updatePortfolio(portfolioId, (portfolio) => ({ ...portfolio, holdings: portfolio.holdings.filter((holding) => holding.id !== holdingId) }));
  }, [updatePortfolio]);

  const restoreHolding = useCallback((portfolioId: string, holding: PortfolioHolding, index: number) => {
    updatePortfolio(portfolioId, (portfolio) => {
      if (portfolio.holdings.length >= MAX_HOLDINGS || portfolio.holdings.some((item) => item.id === holding.id)) return portfolio;
      const holdings = [...portfolio.holdings];
      holdings.splice(Math.max(0, Math.min(index, holdings.length)), 0, holding);
      return { ...portfolio, holdings };
    });
  }, [updatePortfolio]);

  return {
    portfolios: workspace ? getPortfolios(workspace) : [],
    loaded: workspace !== null,
    checked,
    syncError,
    storageError,
    syncing,
    syncPending: Boolean(syncToken && workspace && pending(workspace)),
    conflict: Boolean(conflict),
    deviceCopies: extraPortfolios.length,
    canRecover,
    retrySync: () => requestSync.current(0),
    recoverDevicePortfolios,
    acceptSyncedPortfolios,
    createPortfolio,
    renamePortfolio,
    deletePortfolio,
    restorePortfolio,
    addHolding,
    updateHolding,
    deleteHolding,
    restoreHolding,
  };
}
