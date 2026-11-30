import { NextResponse } from "next/server";
import { normalizePortfoliosPayload } from "@/lib/portfolio-calculations";
import { loadUserPortfolios, saveUserPortfolios } from "@/lib/server/portfolio-store";
import { PORTFOLIO_SYNC_HEADER, normalizePortfolioSyncToken, portfolioWorkspaceId } from "@/lib/server/portfolio-sync";
import { getClientIp, getPortfolioSyncLimiter, isRateLimited } from "@/lib/server/rate-limit";

export const dynamic = "force-dynamic";

function json(body: object, status = 200) {
  return NextResponse.json(body, { status, headers: { "Cache-Control": "private, no-store" } });
}

export async function GET(req: Request): Promise<NextResponse> {
  const token = normalizePortfolioSyncToken(req.headers.get(PORTFOLIO_SYNC_HEADER));
  if (!token) return json({ error: "A private portfolio link is required." }, 401);
  try {
    if (await isRateLimited(getPortfolioSyncLimiter(), getClientIp(req.headers))) return json({ error: "Too many sync requests." }, 429);
    return json({ ok: true, data: await loadUserPortfolios(portfolioWorkspaceId(token)) });
  } catch {
    return json({ error: "Portfolio sync is unavailable." }, 503);
  }
}

export async function PUT(req: Request): Promise<NextResponse> {
  const token = normalizePortfolioSyncToken(req.headers.get(PORTFOLIO_SYNC_HEADER));
  if (!token) return json({ error: "A private portfolio link is required." }, 401);
  try {
    if (await isRateLimited(getPortfolioSyncLimiter(), getClientIp(req.headers))) return json({ error: "Too many sync requests." }, 429);
    if (Number(req.headers.get("Content-Length")) > 1_000_000) return json({ error: "Portfolio data is too large." }, 413);
    const body = await req.json().catch(() => null);
    const baseUpdatedAt = body?.baseUpdatedAt;
    const version = typeof baseUpdatedAt === "string" ? new Date(baseUpdatedAt) : null;
    if (!version || !Number.isFinite(version.getTime()) || version.toISOString() !== baseUpdatedAt || !Array.isArray(body?.portfolios)) {
      return json({ error: "Reload Portfolios before saving again." }, 400);
    }
    const { portfolios } = normalizePortfoliosPayload(body);
    if (portfolios.length !== body.portfolios.length || portfolios.some((portfolio, index) =>
      portfolio.holdings.length !== body.portfolios[index].holdings?.length)) {
      return json({ error: "The portfolio contains invalid entries or exceeds its limits." }, 400);
    }
    const { saved, data } = await saveUserPortfolios(portfolioWorkspaceId(token), baseUpdatedAt, portfolios);
    return json({ ok: saved, data }, saved ? 200 : 409);
  } catch {
    return json({ error: "Portfolio sync failed." }, 503);
  }
}
