/**
 * The second wording of the catalog, for numbers held against the radar.
 *
 * What matters: under `gauge` nothing changes, not even the object; under
 * `radar` no sentence about the forecast still leans on the rain gauges; and
 * an override can never point at a text that does not exist.
 */
import { describe, expect, it } from 'vitest';
import { da } from './da';
import { en } from './en';
import { forTruth, parseTruth } from './truth';
import type { Catalog } from './types';

type Node = Record<string, unknown>;

const catalogs: [string, Catalog][] = [
	['da', da as Catalog],
	['en', en]
];

/** Every text under `node` with its path; a function is called with numbers. */
function texts(node: unknown, path = ''): [string, string][] {
	if (typeof node === 'string') return [[path, node]];
	if (typeof node === 'function') {
		const args = Array.from({ length: node.length }, () => 12);
		return [[path, String((node as (...a: number[]) => unknown)(...args))]];
	}
	return Object.entries(node as Node).flatMap(([key, value]) =>
		texts(value, path ? `${path}.${key}` : key)
	);
}

const at = (node: unknown, path: string): unknown =>
	path.split('.').reduce<unknown>((n, key) => (n as Node | undefined)?.[key], node);

describe('parseTruth', () => {
	it('is gauge unless the server says radar', () => {
		expect(parseTruth('radar')).toBe('radar');
		for (const value of ['gauge', undefined, null, '', 'Radar', 1]) {
			expect(parseTruth(value)).toBe('gauge');
		}
	});
});

describe.each(catalogs)('forTruth, %s', (_name, catalog) => {
	it('hands back the very same catalog under gauge', () => {
		expect(forTruth(catalog, 'gauge')).toBe(catalog);
	});

	it('replaces every text it has a second wording for, and nothing else', () => {
		const radar = forTruth(catalog, 'radar');
		const paths = new Set<string>();
		for (const [path, text] of texts(catalog.radarTruth)) {
			paths.add(path);
			const base = at(catalog, path);
			expect(typeof base, path).toBe(typeof at(catalog.radarTruth, path));
			expect(texts(at(radar, path))[0][1], path).toBe(text);
		}
		for (const [path, text] of texts({ ...catalog, radarTruth: {} })) {
			if (!paths.has(path)) expect(texts(at(radar, path))[0][1], path).toBe(text);
		}
		expect(Array.isArray(radar.about.how)).toBe(true);
		expect(radar.about.how).toHaveLength(catalog.about.how.length);
		expect(forTruth(catalog, 'radar')).toBe(radar);
	});

	it('never leans on the gauges, and explains itself without jargon', () => {
		for (const [path, text] of texts(catalog.radarTruth)) {
			expect(text, path).not.toMatch(/regnmål|måleren|målerne|gauge/i);
			expect(text, path).not.toMatch(
				/kalibre|calibrat|brier|\bcsi\b|\bf1\b|precision|recall|tærskel|threshold|ensemble|!/i
			);
		}
	});

	it('leaves the gauges in the page texts of the other truth only', () => {
		const radar = forTruth(catalog, 'radar');
		const gone = (text: string) => expect(text).not.toMatch(/regnmål|gauge/i);
		gone(radar.panel.gaugeCalibratedNote);
		gone(radar.push.factOnset(47, 50, '26. dec.'));
		radar.about.how.forEach(gone);
		radar.about.limits.forEach(gone);
		gone(radar.about.qualityBody);
		gone(radar.quality.lead);
	});

	it('says "within about", and explains the extra ten minutes once', () => {
		const radar = forTruth(catalog, 'radar');
		const about = /inden for cirka 30 minutter|within about 30 minutes/;
		expect(radar.push.summaryOnset('x', 30, 47, 0)).toMatch(about);
		expect(radar.quality.methods.subscriberRuleOnsetValue('47%', null, 30, 1, 60)).toMatch(about);
		expect(radar.quality.definitions.right(30, 10, 10)).toMatch(about);
		expect(radar.quality.definitions.right(30, 10, 10)).toMatch(/10 minut/);
	});
});
