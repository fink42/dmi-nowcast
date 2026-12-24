/**
 * The same catalog, worded for what the numbers are held against.
 *
 * The served models are judged either by DMI's rain gauges (`gauge`, the
 * original texts) or by the radar (`radar`). Every sentence that names the
 * judge has a second wording under `radarTruth`, at the same path as the
 * original, and `forTruth` lays those over the catalog. A component picks its
 * catalog once and then reads it exactly as before.
 *
 * Which one applies is never a setting here: the panel and the notifications
 * follow `served_truth` from the point forecast, the pages follow `truth` in
 * the quality report. Both are absent from an older server, and absent means
 * `gauge`.
 */
import type { Catalog } from './types';

export type Truth = 'gauge' | 'radar';

/** `radar` only when the server says exactly that. */
export const parseTruth = (value: unknown): Truth => (value === 'radar' ? 'radar' : 'gauge');

const isTree = (value: unknown): value is Record<string, unknown> =>
	typeof value === 'object' && value !== null && !Array.isArray(value);

/** `over` laid on `base`. A list is patched by index, so one sentence can change. */
function lay(base: unknown, over: unknown): unknown {
	if (!isTree(over)) return over;
	if (Array.isArray(base)) return base.map((item, i) => (i in over ? lay(item, over[i]) : item));
	const out: Record<string, unknown> = { ...(base as Record<string, unknown>) };
	for (const [key, value] of Object.entries(over)) out[key] = lay(out[key], value);
	return out;
}

const radarCatalogs = new WeakMap<Catalog, Catalog>();

/** The catalog to read for `truth`; the very same object under `gauge`. */
export function forTruth(t: Catalog, truth: Truth): Catalog {
	if (truth !== 'radar') return t;
	let radar = radarCatalogs.get(t);
	if (radar === undefined) {
		radar = lay(t, t.radarTruth) as Catalog;
		radarCatalogs.set(t, radar);
	}
	return radar;
}
