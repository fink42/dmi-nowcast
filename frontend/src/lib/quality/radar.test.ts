/**
 * A quality report held against the radar: the loader, and the sentences the
 * page builds from it. The fixture is the gauge one, turned into what the
 * producer writes under `truth: "radar"`.
 */
import { describe, expect, it } from 'vitest';
import { clockTime } from '$lib/format';
import { forTruth } from '$lib/i18n';
import { da } from '$lib/i18n/da';
import { en } from '$lib/i18n/en';
import { eventRows } from './events';
import fixture from './fixture.json';
import { parseQuality } from './load';
import { gaugeCheckLine, rainingNowLines, reliabilityCard, warningsCard } from './sentences';
import { stationBrier, stationScore } from './stations';
import { thresholdIntro, thresholdRows } from './thresholds';

type Raw = Record<string, any>;

const gaugeDoc = (): Raw => JSON.parse(JSON.stringify(fixture));

function radarDoc(): Raw {
	const doc = gaugeDoc();
	doc.truth = 'radar';
	doc.windows.gauge = null;
	doc.reliability.gauge = null;
	doc.headline.reliability.gauge = null;
	doc.gauge_check = { warnings: 1150, confirmed: 312, share: 0.271304 };
	doc.methods.radar_rule = {
		wet_mm_h: 0.5,
		radius_km: 1,
		dry_min: 60,
		tolerance_min: 10,
		frame_min: 10
	};
	for (const event of doc.events) {
		event.radar_onset_utc = event.gauge_onset_utc;
		event.gauge_onset_utc = null;
	}
	for (const { properties } of doc.stations.features) {
		properties.brier_radar = properties.brier_gauge;
		properties.brier_gauge = null;
	}
	return doc;
}

const daRadar = forTruth(da, 'radar');
const enRadar = forTruth(en, 'radar');

describe('an old report', () => {
	it('is a gauge report, with nothing of the radar kind in it', () => {
		const report = parseQuality(gaugeDoc())!;
		expect(fixture).not.toHaveProperty('truth');
		expect(report.truth).toBe('gauge');
		expect(report.gauge_check).toBeNull();
		expect(report.methods!.radar_rule).toBeNull();
	});

	it('ignores a stray gauge_check, which only a radar report has', () => {
		const report = parseQuality({
			...gaugeDoc(),
			gauge_check: { warnings: 10, confirmed: 3, share: 0.3 }
		})!;
		expect(report.gauge_check).toBeNull();
	});
});

describe('a radar report', () => {
	const report = parseQuality(radarDoc())!;

	it('loads in full, methods included', () => {
		expect(report.truth).toBe('radar');
		expect(report.reliability.gauge).toBeNull();
		expect(report.reliability.radar).not.toBeNull();
		expect(report.methods!.radar_rule).toMatchObject({ wet_mm_h: 0.5, tolerance_min: 10 });
		expect(report.events).toHaveLength(8);
	});

	it('keeps the page when the definition or the gauge line cannot be read', () => {
		const doc = radarDoc();
		doc.methods.radar_rule = { wet_mm_h: 'half' };
		doc.gauge_check = { warnings: 0, confirmed: 0, share: null };
		const broken = parseQuality(doc)!;
		expect(broken.methods).not.toBeNull();
		expect(broken.methods!.radar_rule).toBeNull();
		expect(broken.gauge_check).toBeNull();
	});

	it('says right and wrong, not hits and false alarms', () => {
		const text = (card: { segments: { text: string }[] }) =>
			card.segments.map((s) => s.text).join('');
		const card = warningsCard(daRadar, 'da', report.headline.warnings);
		expect(text(card)).toContain('rigtige');
		expect(text(card)).toContain('forkerte');
		// p50 is +4: the rain came before we said.
		expect(text(card)).toContain('4 min tidligere');
		expect(text(reliabilityCard(enRadar, 'en', report.headline.reliability))).toContain(
			'the radar sees rain'
		);
	});

	it('has one line about the gauges', () => {
		expect(gaugeCheckLine(enRadar, 'en', report.gauge_check)).toBe(
			'Rain gauges on the ground confirmed 312 of 1,150 notifications (27%).'
		);
		expect(gaugeCheckLine(daRadar, 'da', report.gauge_check)).toBe(
			'Regnmålere på jorden bekræftede 312 af 1.150 varsler (27 %).'
		);
		expect(gaugeCheckLine(da, 'da', null)).toBeNull();
	});

	it('reads the start of the rain and the score from the radar fields', () => {
		const rows = eventRows(enRadar, 'en', report.events);
		const hit = report.events!.findIndex((e) => e.outcome === 'hit');
		expect(rows[hit].happened).toContain(clockTime(report.events![hit].radar_onset_utc!, 'en'));
		const miss = report.events!.findIndex((e) => e.outcome === 'false_alarm');
		expect(rows[miss].happened).toBe(enRadar.quality.events.noRain);

		const ring = report.stations!.features.find((f) => f.properties.warn_pod === null)!;
		expect(stationBrier(ring.properties)).not.toBeNull();
		expect(stationScore(ring.properties, 0.4).basis).toBe('brier');
	});

	it('never says that radar and gauges disagree', () => {
		// The fixture's 45-minute row does disagree, which a gauge page notes.
		expect(thresholdRows(en, 'en', parseQuality(gaugeDoc())!.thresholds)[2].note).toBe(
			en.quality.thresholds.disagrees
		);
		const rows = thresholdRows(enRadar, 'en', report.thresholds);
		expect(rows[2].note).toBeNull();
		expect(rows[3].note).toBe(enRadar.quality.thresholds.insufficient);
		expect(thresholdIntro(enRadar, report.thresholds)).not.toMatch(/gauge/);
	});

	it('compares "raining now" with the image of that moment', () => {
		const lines = rainingNowLines(daRadar, 'da', report.raining_now)!;
		expect(lines.sentence).toContain('Da billedet for det øjeblik kom');
		expect(lines.sentence).not.toMatch(/jorden|måler/);
	});
});
