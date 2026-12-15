// piecewise.test.ts
import { describe, expect, test } from 'vitest';
import { findIntersection, piecewise, FittedSegment, adjustSegmentsToSnapIntersections } from '../src/piecewise.js'; // note the .js extension for ESM
import seedrandom from 'seedrandom';

describe('piecewise regression', () => {
    test('should produce expected segments', () => {
        // const t = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        // const v = [1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 7];

        const t = [55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70];
        const v = [
            4672.92, // 55
            5037.72, // 56
            5402.4, // 57
            5675.88, // 58
            5957.04, // 59
            6230.64, // 60
            6504.12, // 61
            6777.72, // 62
            7051.2, // 63
            7324.8, // 64
            7598.28, // 65 first point of second segment, last point of first segment
            7598.28, // 66
            7598.28, // 67
            7598.28, // 68
            7598.28, // 69
            7598.28, // 70
        ];

        const model = piecewise(t, v);

        // Expect two segments
        expect(model.segments.length).toBe(2);

        // Optionally, add more checks on the boundaries or coefficients
        expect(model.segments[0].start_t).toBe(55);
        expect(model.segments[0].end_t).toBe(65);
        expect(model.segments[1].start_t).toBe(66);
        expect(model.segments[1].end_t).toBe(70);
    });
});

describe('piecewise regression fake data', () => {
    test('should produce expected segments', () => {
        // populate t with 1 to 13
        const t = Array.from({ length: 16 }, (_, i) => i + 1);
        // populate v with 1 6 times and 7 7 times
        const v = [...Array.from({ length: 10 }, (_, i) => i + 1), ...Array.from({ length: 6 }, () => 11)];

        const model = piecewise(t, v);

        expect(model.segments.length).toBe(2);

        // Optionally, add more checks on the boundaries or coefficients
        expect(model.segments[0].start_t).toBe(1);
        expect(model.segments[0].end_t).toBe(11);
        expect(model.segments[1].start_t).toBe(12);
        expect(model.segments[1].end_t).toBe(16);
    });
});

describe('Single Line Test', () => {
    /**
     * Generate a standard normal random number using the Box–Muller transform.
     * We assume that rng() returns a uniform random number in (0,1).
     */
    function randomNormal(rng: seedrandom.PRNG): number {
        let u: number, v: number;
        // Avoid u or v being 0.
        do {
            u = rng();
        } while (u === 0);
        do {
            v = rng();
        } while (v === 0);
        return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    }

    test('should yield a single segment with coefficients near the true values', () => {
        // Seed the random number generator.
        const rng = seedrandom('1');
        const intercept = -45.0;
        const slope = 0.7;

        // Generate t as an array of integers from 0 to 1999.
        const t = Array.from({ length: 2000 }, (_, i) => i);

        // Generate v as: intercept + slope*t + Gaussian noise.
        const v = t.map((tVal) => intercept + slope * tVal + randomNormal(rng));

        // Fit the piecewise regression.
        const model = piecewise(t, v);

        // Assert that a single segment is found.
        expect(model.segments.length).toBe(1);
        const seg = model.segments[0];

        // Assert the segment covers the whole domain.
        expect(seg.start_t).toBe(0);
        expect(seg.end_t).toBe(1999);

        // Assert that the regression coefficients are close to the original values.
        // Using toBeCloseTo with precision 0 means the values are equal when rounded to 0 decimals.
        expect(seg.coeffs.intercept).toBeCloseTo(intercept, 0);
        expect(seg.coeffs.slope).toBeCloseTo(slope, 0);
    });
});

// Test 1: Five Segments
describe('Test Five Segments', () => {
    test('should find five segments with proper breakpoints and slopes of 1', () => {
        // Generate data: t from 1900 to 1999 and v = t % 20.
        const t = Array.from({ length: 100 }, (_, i) => 1900 + i);
        const v = t.map((tVal) => tVal % 20);

        // Fit the piecewise regression.
        const model = piecewise(t, v);

        // Expect five segments.
        expect(model.segments.length).toBe(5);

        // Every segment should have a slope of approximately 1.
        model.segments.forEach((seg) => {
            expect(seg.coeffs.slope).toBeCloseTo(1.0);
        });

        // Verify the segments start at the correct times.
        expect(model.segments[0].start_t).toBe(1900);
        expect(model.segments[1].start_t).toBe(1920);
        expect(model.segments[2].start_t).toBe(1940);
        expect(model.segments[3].start_t).toBe(1960);
        expect(model.segments[4].start_t).toBe(1980);
    });
});

// Test 1: Five Segments
describe('Test Wavy Line', () => {
    test('should find five segments with proper breakpoints and slopes of 1', () => {
        // Generate data: t from 1900 to 1999 and v = t % 20.
        const t = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
            29, 30,
        ];
        const v = [
            39, 43, 54, 57, 62, 17, 18, 46, 50, 54, 58, 65, 17, 16, 56, 60, 65, 71, 75, 19, 18, 63, 63, 66, 70, 72, 18,
            18, 60, 71, 77,
        ];

        // Fit the piecewise regression.
        // const threshold = .001; // Adjusted threshold for more sensitivity
        const model = piecewise(t, v);

        // Expect five segments.
        expect(model.segments.length).toBe(5);
    });
});

// Test 2: Messy t-values
describe('Test Messy t-values', () => {
    test('should handle uneven, out-of-order, float t-values and produce two constant segments', () => {
        // Generate data.
        const t = [1.0, 0.2, 0.5, 0.4, 2.3, 1.1];
        const v = [5, 0, 0, 0, 5, 5];

        // Fit the piecewise regression.
        const model = piecewise(t, v);

        // Expect two segments.
        expect(model.segments.length).toBe(2);
        const [seg1, seg2] = model.segments;

        // After preprocessing the t-values are sorted.
        // Expected: first segment covers t in [0.2, 1.0] with constant value 0,
        // and second covers [1.0, 2.3] with constant value 5.
        expect(seg1.start_t).toBe(0.2);
        expect(seg1.end_t).toBe(0.5);

        // THESE TWO ARE FAILING:
        /*
    Expected: 0
    Received: -2.3381294964028774
    */
        expect(seg1.coeffs.intercept).toBeCloseTo(0);

        /*
      Expected: 0
      Received: 6.834532374100719
    */
        expect(seg1.coeffs.slope).toBeCloseTo(0);

        // expect(seg2.start_t).toBe(1.0);
        expect(seg2.end_t).toBe(2.3);
        expect(seg2.coeffs.intercept).toBeCloseTo(5);
        expect(seg2.coeffs.slope).toBeCloseTo(0);
    });
});

// Test 3: Non-Unique t-values
describe('Test Non-Unique t-values', () => {
    test('should assign all points with the same t to the same segment', () => {
        // Seeded, so the noise is the same on every run
        const rng = seedrandom('1');

        // Generate first part: t1 from 0 to 99, Gaussian noise around mean 3.
        const t1 = Array.from({ length: 100 }, (_, i) => i);
        const v1 = Array.from({ length: 100 }, () => 3 + boxMullerRandom(rng));

        // Generate second part: t2 from 99 to 198.
        const t2 = Array.from({ length: 100 }, (_, i) => 99 + i);
        const v2 = Array.from({ length: 100 }, () => 20 + boxMullerRandom(rng));

        // Combine the two datasets.
        const t = [...t1, ...t2];
        const v = [...v1, ...v2];

        // Fit the piecewise regression.
        const model = piecewise(t, v);

        // Expect two segments.
        expect(model.segments.length).toBe(2);
        const [seg1, seg2] = model.segments;

        expect(seg1.end_t).toBe(seg2.start_t - 1);
    });
});

describe('Test single line with NaNs', () => {
    test('should handle NaN values correctly and exclude them from segment domains', () => {
        // Use a deterministic approach to match np.random.seed(1)
        // Create a simple pseudo-random number generator with a seed
        const seed = 1;
        function seededRandom(seed: number, i: number): number {
            const x = Math.sin(seed + i) * 10000;
            return x - Math.floor(x) - 0.5; // Range roughly -0.5 to 0.5
        }

        // Generate data with linear trend and noise
        const intercept = -45.0;
        const slope = 0.7;
        const t = Array.from({ length: 2000 }, (_, i) => i);
        const v = t.map((tVal, i) => intercept + slope * tVal + seededRandom(seed, i));

        // Introduce NaNs at specific positions
        [0, 24, 400, 401, 402, 1000, 1999].forEach((idx) => {
            v[idx] = NaN;
        });

        // Fit the piecewise regression
        const model = piecewise(t, v);

        // A single segment should be found, encompassing the whole domain
        // (excluding the leading and trailing NaNs)
        expect(model.segments.length).toBe(1);

        const seg = model.segments[0];
        expect(seg.start_t).toBe(1);
        expect(seg.end_t).toBe(1998);

        // Coefficients should approximately match those used to generate the data
        expect(seg.coeffs.intercept).toBeCloseTo(intercept, 0);
        expect(seg.coeffs.slope).toBeCloseTo(slope, 0);
    });
});

describe('Test segment intersection', () => {
    test('should find intersection between two segments', async () => {
        const t_data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        const v_data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10, 10];

        const model = piecewise(t_data, v_data, 0.01);

        // Check for intersection between the first two segments (if there are at least two).
        if (model.segments.length >= 2) {
            const intersection = findIntersection(model.segments[0], model.segments[1], 0.15);
            const mergedSegments = adjustSegmentsToSnapIntersections(model.segments, 0.15);

            expect(mergedSegments.length).toBe(2);
            expect(mergedSegments[0].end_t).toBe(10);
            expect(mergedSegments[1].start_t).toBe(10);
            expect(intersection?.intersects).toBe(true);
            expect(intersection?.point?.t).toBe(10);
            expect(intersection?.point?.y).toBe(10);
        }
    });

    test("should find intersection even if they're a bit off", async () => {
        const segments = [
            {
                start_t: 55,
                end_t: 65,
                coeffs: { intercept: -10963.723636363637, slope: 286.11163636363636 },
            },
            {
                start_t: 66,
                end_t: 70,
                coeffs: { intercept: 7598.28, slope: 0 },
            },
        ] as FittedSegment[];
        const intersection = findIntersection(segments[0], segments[1]);

        expect(intersection?.intersects).toBe(true);
        expect(intersection?.point?.t).toBeCloseTo(64.87678);
        expect(intersection?.point?.y).toBeCloseTo(7598.28);
    });
});

describe('Test data that should not be segmented', () => {
    test('should not segment data that is already a single line', () => {
        const t = Array.from({ length: 6 }, (_, i) => i);
        const v = t.map((tVal) => 2 * tVal + 3); // Linear function
        const model = piecewise(t, v);
        expect(model.segments.length).toBe(1);
        expect(model.segments[0].start_t).toBe(0);
        expect(model.segments[0].end_t).toBe(5);
        expect(model.segments[0].coeffs.intercept).toBeCloseTo(3);
        expect(model.segments[0].coeffs.slope).toBeCloseTo(2);
    });
});

/**
 * Helper function: Generate a standard normally distributed number using the Box–Muller transform, from a seeded
 * random number generator.
 */
function boxMullerRandom(rng: seedrandom.PRNG): number {
    let u = 0,
        v = 0;
    // Avoid u or v being 0.
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

describe('noise on nearly straight data', () => {
    const ages = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
    const ranges = (model: ReturnType<typeof piecewise>) => model.segments.map((s) => `${s.start_t}-${s.end_t}`);

    test('should not split a line on cent rounding (real data from wrs-chart)', () => {
        // Monthly benefits rounded to the cent, times 12: steps of 1,136.04 with an extra 12 cents every fifth year
        const t = ages(48, 70);
        const v = [
            49291.8, 50427.84, 51563.880000000005, 52700.04, 53836.08, 54972.119999999995, 56108.16, 57244.2, 58380.36,
            59516.4, 60652.44, 61788.479999999996, 62924.520000000004, 64060.68, 65196.72, 66332.76000000001, 67468.8,
            68604.84, 69741, 70877.04000000001, 72013.08, 73149.12, 74285.16,
        ];

        expect(ranges(piecewise(t, v))).toEqual(['48-70']);
    });

    test('should not split a line on floating-point error', () => {
        const t = ages(48, 70);
        const v = t.map((_, i) => 49291.8 + 1136.04 * i);

        expect(ranges(piecewise(t, v))).toEqual(['48-70']);
    });

    test('should keep a real jump', () => {
        // Slowly rising until 61, then a jump at 62
        const t = ages(55, 72);
        const v = t.map((a) => (a < 62 ? 553.2 + 68.52 * (a - 55) : 22756.92 + 2127.08 * (a - 62)));

        expect(ranges(piecewise(t, v))).toEqual(['55-61', '62-72']);
    });

    test('should split on noise again with min_cost_frac set to 0 (the old behavior)', () => {
        const t = ages(48, 70);
        const v = t.map((_, i) => 49291.8 + 1136.04 * i);

        expect(piecewise(t, v, 0.03, 0).segments.length).toBeGreaterThan(1);
    });

    test('should treat bigger breaks as noise with a higher min_cost_frac', () => {
        // A 1,000-a-year rise that bends to 950 a year: a 5% change of slope
        const t = ages(50, 70);
        const v = t.map((a) => (a <= 60 ? 1000 * (a - 50) : 10000 + 950 * (a - 60)));

        expect(piecewise(t, v).segments.length).toBe(2);
        expect(piecewise(t, v, 0.03, 0.01).segments.length).toBe(1);
    });

    test('should keep a real change of slope', () => {
        // Rises 1,000 a year to 60, then 600 a year, continuing from the same value
        const t = ages(50, 70);
        const v = t.map((a) => (a <= 60 ? 1000 * (a - 50) : 10000 + 600 * (a - 60)));

        expect(piecewise(t, v).segments.length).toBe(2);
    });
});

describe('segments option', () => {
    const t = Array.from({ length: 41 }, (_, i) => i);
    const v = t.map((x) => 1000 * 1.07 ** x); // exponential growth: a smooth curve with no sharp bend

    // Sum of squared errors of the data against the segment covering each point
    const squaredError = (segments: FittedSegment[]) =>
        t.reduce((sum, x, i) => {
            const seg = segments.find((s) => x >= s.start_t && x <= s.end_t)!;
            return sum + (v[i] - (seg.coeffs.intercept + seg.coeffs.slope * x)) ** 2;
        }, 0);

    test('the stopping rule finds where a smooth curve bends most', () => {
        expect(piecewise(t, v).segments.length).toBe(3);
    });

    test('a few points at a jump are not a segment of their own', () => {
        // Two points share t = 99, one at each level, and form a short stretch at the jump
        for (let seed = 1; seed <= 20; seed++) {
            const rng = seedrandom(String(seed));
            const t = [...Array.from({ length: 100 }, (_, i) => i), ...Array.from({ length: 100 }, (_, i) => 99 + i)];
            const v = t.map((x, i) => (i < 100 ? 3 : 20) + boxMullerRandom(rng));
            expect(piecewise(t, v).segments.length).toBe(2);
        }
    });

    test('an outlier is not a segment of its own', () => {
        for (let seed = 1; seed <= 20; seed++) {
            const rng = seedrandom(String(seed));
            const t = Array.from({ length: 200 }, (_, i) => i);
            const v = t.map(
                (x) => (x < 100 ? 0.2 * x : 20 - 0.2 * (x - 100)) + boxMullerRandom(rng) + (x === 50 ? 20 : 0),
            );
            expect(piecewise(t, v).segments.length).toBe(2);
        }
    });

    test('short data can still have short segments', () => {
        // Three pieces of four points, with a jump between each
        const t = Array.from({ length: 12 }, (_, i) => i);
        const v = t.map((x) => (x < 4 ? x : x < 8 ? 20 - x : x - 8));
        expect(piecewise(t, v).segments.map((s) => s.start_t)).toEqual([0, 4, 8]);
    });

    test('the stopping rule gives a wave one line for each rise and fall', () => {
        // The demo's wave: it turns four times
        const x = Array.from({ length: 61 }, (_, i) => i);
        const { segments } = piecewise(
            x,
            x.map((i) => Math.sin(i / 5) * 10),
        );
        expect(segments.map((s) => Math.sign(s.coeffs.slope))).toEqual([1, -1, 1, -1, 1]);
    });

    test('fits exactly the number of segments asked for', () => {
        for (const n of [1, 2, 4, 8, 12]) {
            expect(piecewise(t, v, { segments: n }).segments.length).toBe(n);
        }
    });

    test('the segments cover the data in order, without gaps', () => {
        const { segments } = piecewise(t, v, { segments: 6 });
        expect(segments[0].start_t).toBe(0);
        expect(segments.at(-1)!.end_t).toBe(40);
        for (let i = 1; i < segments.length; i++) {
            expect(segments[i].start_t).toBe(segments[i - 1].end_t + 1);
        }
    });

    test('more segments follow the curve more closely', () => {
        const errors = [1, 2, 4, 8].map((n) => squaredError(piecewise(t, v, { segments: n }).segments));
        for (let i = 1; i < errors.length; i++) {
            expect(errors[i]).toBeLessThan(errors[i - 1]);
        }
    });

    test('asking for more segments than the data allows gives as many as it can', () => {
        const few = [0, 1, 2, 3, 4, 5];
        expect(
            piecewise(
                few,
                few.map((x) => x * x),
                { segments: 10 },
            ).segments.length,
        ).toBe(3);
    });

    test('options give the same result as the positional arguments', () => {
        const w = [...Array.from({ length: 10 }, (_, i) => i + 1), ...Array.from({ length: 6 }, () => 11)];
        const x = Array.from({ length: 16 }, (_, i) => i + 1);
        expect(piecewise(x, w, { min_stop_frac: 0.05, min_cost_frac: 0 })).toEqual(piecewise(x, w, 0.05, 0));
        expect(piecewise(x, w, {})).toEqual(piecewise(x, w));
        expect(piecewise(x, w, undefined, 0)).toEqual(piecewise(x, w, { min_cost_frac: 0 }));
    });

    test('rejects a segment count that is not a whole number of at least 1', () => {
        for (const n of [0, -1, 2.5, NaN]) {
            expect(() => piecewise(t, v, { segments: n })).toThrow(RangeError);
        }
    });
});
