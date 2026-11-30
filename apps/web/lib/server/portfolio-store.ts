import { neon } from "@neondatabase/serverless";
import { normalizePortfoliosPayload } from "@/lib/portfolio-calculations";
import { EMPTY_PORTFOLIOS, type Portfolio, type PortfoliosPayload } from "@/lib/portfolio-types";

function getSql() {
  const url = process.env.DATABASE_URL;
  if (!url) throw new Error("DATABASE_URL is not configured.");
  return neon(url);
}

let schemaPromise: Promise<void> | null = null;

export async function ensurePortfolioSchema(): Promise<void> {
  if (!schemaPromise) {
    const sql = getSql();
    schemaPromise = sql`
      CREATE TABLE IF NOT EXISTS user_portfolios (
        user_id TEXT PRIMARY KEY,
        portfolios JSONB NOT NULL DEFAULT '[]'::jsonb,
        client_updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
      )
    `.then(() => undefined).catch((error) => {
      schemaPromise = null;
      throw error;
    });
  }
  await schemaPromise;
}

export async function loadUserPortfolios(userId: string): Promise<PortfoliosPayload> {
  await ensurePortfolioSchema();
  const sql = getSql();
  const rows = await sql`
    SELECT portfolios, client_updated_at
    FROM user_portfolios
    WHERE user_id = ${userId}
    LIMIT 1
  ` as unknown as Array<{ portfolios: unknown; client_updated_at: string | Date }>;
  if (!rows[0]) return EMPTY_PORTFOLIOS;
  return normalizePortfoliosPayload({
    portfolios: rows[0].portfolios,
    updatedAt: new Date(rows[0].client_updated_at).toISOString(),
  });
}

export async function saveUserPortfolios(userId: string, baseUpdatedAt: string, portfolios: Portfolio[]) {
  await ensurePortfolioSchema();
  const sql = getSql();
  const serialized = JSON.stringify(portfolios);
  // Keep the existing column for compatibility, but issue new versions on the server.
  const rows = baseUpdatedAt === EMPTY_PORTFOLIOS.updatedAt
    ? await sql`
        INSERT INTO user_portfolios (user_id, portfolios, client_updated_at, updated_at)
        VALUES (${userId}, ${serialized}::jsonb, date_trunc('milliseconds', now()), now())
        ON CONFLICT (user_id) DO NOTHING
        RETURNING client_updated_at
      `
    : await sql`
        UPDATE user_portfolios
        SET portfolios = ${serialized}::jsonb,
            client_updated_at = GREATEST(date_trunc('milliseconds', now()), date_trunc('milliseconds', client_updated_at) + interval '1 millisecond'),
            updated_at = now()
        WHERE user_id = ${userId} AND date_trunc('milliseconds', client_updated_at) = ${baseUpdatedAt}::timestamptz
        RETURNING client_updated_at
      `;
  if (!rows[0]) return { saved: false, data: await loadUserPortfolios(userId) };
  return { saved: true, data: { portfolios, updatedAt: new Date(rows[0].client_updated_at).toISOString() } };
}
