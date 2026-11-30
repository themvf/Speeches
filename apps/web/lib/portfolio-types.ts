export interface PortfolioHolding {
  id: string;
  symbol: string;
  shares: number;
  tradePrice: number;
  tradeDate?: string;
  createdAt: string;
}

export interface Portfolio {
  id: string;
  name: string;
  holdings: PortfolioHolding[];
  createdAt: string;
  updatedAt: string;
}

export interface PortfoliosPayload {
  portfolios: Portfolio[];
  updatedAt: string;
}

export const EMPTY_PORTFOLIOS: PortfoliosPayload = { portfolios: [], updatedAt: new Date(0).toISOString() };

export interface PortfolioQuote {
  symbol: string;
  name: string;
  price: number;
  fiftyTwoWeekLow: number | null;
  fiftyTwoWeekHigh: number | null;
  change: number;
  pct: number;
  status: "OPEN" | "PRE" | "AFTER" | "CLOSED";
  asOf: string;
  currency: string;
  provider: "Yahoo Finance";
}

export interface PortfolioCandle {
  t: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number | null;
}
