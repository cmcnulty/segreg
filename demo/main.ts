import {
    Chart,
    LinearScale,
    LineController,
    LineElement,
    PointElement,
    ScatterController,
    Tooltip,
    type ChartDataset,
} from 'chart.js';
import { adjustSegmentsToSnapIntersections, piecewise } from '../src/piecewise.js';

Chart.register(ScatterController, LineController, PointElement, LineElement, LinearScale, Tooltip);

type Point = { x: number; y: number };

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
const zip = (t: number[], v: number[]): Point[] => t.map((x, i) => ({ x, y: v[i] }));

// A seeded random number generator, so the same data always gets the same noise
function mulberry32(seed: number) {
    return () => {
        seed = (seed + 0x6d2b79f5) | 0;
        let r = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
        return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
}

// Normally distributed values with a standard deviation of 1
function normals(seed: number) {
    const random = mulberry32(seed);
    return () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}

// Data whose trend changes. Several are the tests' data sets; the V is the example in Datadog's post.
const presets: Record<string, () => Point[]> = {
    scurve: () => {
        const noise = normals(7);
        return range(0, 40).map((x) => ({ x, y: 100 / (1 + Math.exp(-(x - 20) / 3)) + noise() * 2 }));
    },
    exponential: () => range(0, 40).map((x) => ({ x, y: 1000 * 1.07 ** x })),
    wave: () => range(0, 60).map((x) => ({ x, y: Math.sin(x / 5) * 10 })),
    benefit: () =>
        zip(
            range(55, 70),
            [
                4672.92, 5037.72, 5402.4, 5675.88, 5957.04, 6230.64, 6504.12, 6777.72, 7051.2, 7324.8, 7598.28, 7598.28,
                7598.28, 7598.28, 7598.28, 7598.28,
            ],
        ),
    v: () => {
        const noise = normals(3);
        return range(0, 24).map((x) => ({ x, y: Math.abs(x - 7) + noise() * 2 }));
    },
    sawtooth: () =>
        zip(
            range(1900, 1999),
            range(1900, 1999).map((t) => t % 20),
        ),
    wavy: () =>
        zip(
            range(0, 30),
            [
                39, 43, 54, 57, 62, 17, 18, 46, 50, 54, 58, 65, 17, 16, 56, 60, 65, 71, 75, 19, 18, 63, 63, 66, 70, 72,
                18, 18, 60, 71, 77,
            ],
        ),
    line: () => {
        const noise = normals(11);
        // About 400 points: with only a few dozen, segreg can mistake the noise for bends
        return range(0, 399).map((i) => {
            const x = i / 10;
            return { x, y: 2 + 0.5 * x + noise() * 2 };
        });
    },
    empty: () => [],
};

function withNoise(points: Point[], percent: number): Point[] {
    if (percent === 0 || points.length === 0) return points;
    const ys = points.map((p) => p.y);
    const scale = ((Math.max(...ys) - Math.min(...ys)) * percent) / 100;
    const noise = normals(1);
    return points.map((p) => ({ x: p.x, y: p.y + noise() * scale }));
}

const form = document.querySelector<HTMLFormElement>('#inputs')!;
const $ = (id: string) => document.getElementById(id)!;
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const number = (n: number) => n.toLocaleString('en-US', { maximumFractionDigits: 3 });
$('version').textContent = `v${__VERSION__}`;

// Ordinary least squares: the single straight line that fits the points best
function oneLine(points: Point[]) {
    const n = points.length;
    const meanX = points.reduce((a, p) => a + p.x, 0) / n;
    const meanY = points.reduce((a, p) => a + p.y, 0) / n;
    const sxx = points.reduce((a, p) => a + (p.x - meanX) ** 2, 0);
    const slope = sxx === 0 ? 0 : points.reduce((a, p) => a + (p.x - meanX) * (p.y - meanY), 0) / sxx;
    return { slope, intercept: meanY - slope * meanX };
}

// Sum of squared errors of the points against the line covering each one
function squaredError(points: Point[], lineAt: (x: number) => { slope: number; intercept: number } | undefined) {
    return points.reduce((sum, p) => {
        const line = lineAt(p.x);
        return line ? sum + (p.y - (line.intercept + line.slope * p.x)) ** 2 : sum;
    }, 0);
}

let added: Point[] = [];
let chart: Chart | undefined;

function render() {
    const data = new FormData(form);
    const noise = Number(data.get('noise'));
    // Read directly: disabled controls are left out of FormData
    const control = (name: string) => (form.elements.namedItem(name) as HTMLInputElement | HTMLSelectElement).value;
    const stop = Number(control('stop'));
    const cost = Number(control('cost'));
    const snap = data.get('snap') === 'on';
    const compare = data.get('compare') === 'on';
    const lines = Number(data.get('lines'));
    (form.elements.namedItem('linesOut') as HTMLOutputElement).value = lines ? String(lines) : 'automatic';
    ($('rule') as HTMLFieldSetElement).disabled = lines > 0;
    (form.elements.namedItem('noiseOut') as HTMLOutputElement).value = `${noise}% of the range`;
    (form.elements.namedItem('stopOut') as HTMLOutputElement).value = String(stop);

    const points = [...withNoise(presets[String(data.get('preset'))](), noise), ...added];
    const t = points.map((p) => p.x);
    const v = points.map((p) => p.y);
    const options = lines ? { segments: lines } : { min_stop_frac: stop, min_cost_frac: cost };
    const fitted = points.length >= 2 ? piecewise(t, v, options).segments : [];
    const segments = snap ? adjustSegmentsToSnapIntersections(fitted) : fitted;

    // How much less error the segments leave than one straight line
    const single = points.length >= 2 ? oneLine(points) : undefined;
    const singleError = single ? squaredError(points, () => single) : 0;
    const segmentsError = squaredError(points, (x) => {
        const s = segments.find((seg) => x >= seg.start_t && x <= seg.end_t) ?? segments.at(-1);
        return s?.coeffs;
    });
    $('better').textContent =
        singleError > 0 ? `${Math.max(0, Math.round((1 - segmentsError / singleError) * 100))}% less` : '–';

    $('count').textContent = String(segments.length);
    $('points').textContent = String(points.length);
    $('segments').innerHTML = segments
        .map(
            (s, i) =>
                `<tr><td>${i + 1}</td><td>${number(s.start_t)}</td><td>${number(s.end_t)}</td><td>${number(s.coeffs.slope)}</td><td>${number(s.coeffs.intercept)}</td></tr>`,
        )
        .join('');
    $('code').textContent = [
        `import { piecewise${snap ? ', adjustSegmentsToSnapIntersections' : ''} } from 'segreg';`,
        '',
        `const { segments } = piecewise(t, v, ${lines ? `{ segments: ${lines} }` : `{ min_stop_frac: ${stop}, min_cost_frac: ${cost} }`});`,
        ...(snap ? ['const joined = adjustSegmentsToSnapIntersections(segments);'] : []),
        `// ${segments.length} segment${segments.length === 1 ? '' : 's'}: [{ start_t, end_t, coeffs: { slope, intercept } }, ...]`,
    ].join('\n');

    const colors = [css('--series-2'), css('--series-3')];
    const datasets: ChartDataset<'scatter' | 'line', Point[]>[] = [
        {
            type: 'scatter',
            label: 'Data',
            data: points,
            backgroundColor: css('--series-1'),
            pointRadius: points.length > 150 ? 2 : 3.5,
        },
        ...(compare && single && points.length
            ? [
                  {
                      type: 'line' as const,
                      label: 'One straight line',
                      data: [Math.min(...t), Math.max(...t)].map((x) => ({
                          x,
                          y: single.intercept + single.slope * x,
                      })),
                      borderColor: css('--muted'),
                      borderDash: [6, 5],
                      borderWidth: 2,
                      pointRadius: 0,
                  },
              ]
            : []),
        ...segments.map((s, i): ChartDataset<'line', Point[]> => ({
            type: 'line',
            label: `Segment ${i + 1}`,
            data: [s.start_t, s.end_t].map((x) => ({ x, y: s.coeffs.intercept + s.coeffs.slope * x })),
            borderColor: colors[i % 2],
            borderWidth: 3,
            pointRadius: 0,
        })),
    ];

    if (chart) {
        chart.data.datasets = datasets as ChartDataset[];
        chart.update();
        return;
    }
    chart = new Chart($('chart') as HTMLCanvasElement, {
        type: 'scatter',
        data: { datasets: datasets as ChartDataset<'scatter'>[] },
        options: {
            maintainAspectRatio: false,
            animation: false,
            scales: { x: { title: { display: true, text: 't' } }, y: { title: { display: true, text: 'v' } } },
            onClick: (event, _elements, c) => {
                if (event.x === null || event.y === null) return;
                added.push({ x: c.scales.x.getValueForPixel(event.x)!, y: c.scales.y.getValueForPixel(event.y)! });
                render();
            },
        },
    });
}

form.addEventListener('input', (event) => {
    // A new data set starts without the points added to the last one
    if ((event.target as HTMLElement).getAttribute('name') === 'preset') added = [];
    render();
});
$('clear').addEventListener('click', () => {
    added = [];
    render();
});
render();
