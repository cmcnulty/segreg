import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));

// `vite demo` / `vite build demo` run with demo/ as the root. The demo imports the library from src/,
// so it always shows the current code. The build goes to site/, which CI deploys with the coverage report.
export default defineConfig({
    base: './',
    define: { __VERSION__: JSON.stringify(pkg.version) },
    build: { outDir: '../site', emptyOutDir: true },
});
