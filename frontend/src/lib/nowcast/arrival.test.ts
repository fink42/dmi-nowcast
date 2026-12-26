/**
 * The arrival time, against the numbers the Python side is tested on. The
 * file is shared (`tests/fixtures/arrival_cases.json`), so neither
 * implementation can change alone.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { arrivalMin, type CurvePoint } from './arrival';

interface Case {
	name: string;
	p: Record<string, number | null>;
	stated: number | null;
	always: number | null;
}

const { cases } = JSON.parse(
	readFileSync(
		path.resolve(import.meta.dirname, '../../../../tests/fixtures/arrival_cases.json'),
		'utf8'
	)
) as { cases: Case[] };

const curve = (p: Case['p']): CurvePoint[] =>
	Object.entries(p).map(([lead, value]) => ({ leadMin: Number(lead), p: value }));

function expectMinutes(got: number | null, expected: number | null) {
	if (expected === null) expect(got).toBeNull();
	else expect(got).toBeCloseTo(expected, 9);
}

describe('arrivalMin', () => {
	it('has cases to run', () => expect(cases.length).toBeGreaterThan(10));

	it.each(cases)('$name', ({ p, stated, always }) => {
		expectMinutes(arrivalMin(curve(p)), stated);
		expectMinutes(arrivalMin(curve(p), true), always);
	});

	it('does not depend on the order the leads came in', () => {
		const example = curve(cases[0].p);
		expectMinutes(arrivalMin([...example].reverse()), cases[0].stated);
	});

	it('reads a number that is not one as unknown', () => {
		const example = curve(cases[0].p);
		example[2].p = NaN;
		expect(arrivalMin(example, true)).toBeNull();
	});
});
