import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function discoverMpaInputs(rootDir: string): Record<string, string> {
  const inputs: Record<string, string> = {
    main: path.resolve(rootDir, 'index.html'),
  };

  if (!fs.existsSync(rootDir)) {
    return inputs;
  }

  const entries = fs.readdirSync(rootDir, { withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    if (/^[0-3][0-9]-[a-z0-9-]+$/.test(entry.name)) {
      const htmlPath = path.resolve(rootDir, entry.name, 'index.html');
      if (fs.existsSync(htmlPath)) {
        inputs[entry.name] = htmlPath;
      }
    }
  }

  // Standalone side-quest MPA routes under side/<slug>/index.html
  const sideRoot = path.resolve(rootDir, 'side');
  if (fs.existsSync(sideRoot)) {
    const sideEntries = fs.readdirSync(sideRoot, { withFileTypes: true });
    for (const entry of sideEntries) {
      if (!entry.isDirectory()) continue;
      if (/^[a-z0-9-]+$/.test(entry.name)) {
        const htmlPath = path.resolve(sideRoot, entry.name, 'index.html');
        if (fs.existsSync(htmlPath)) {
          inputs[`side/${entry.name}`] = htmlPath;
        }
      }
    }
  }

  // Archived Standby Ideas & tangent MPA routes under standby/<slug>/index.html
  const standbyRoot = path.resolve(rootDir, 'standby');
  if (fs.existsSync(standbyRoot)) {
    const standbyEntries = fs.readdirSync(standbyRoot, { withFileTypes: true });
    for (const entry of standbyEntries) {
      if (!entry.isDirectory()) continue;
      if (/^[a-z0-9-]+$/.test(entry.name)) {
        const htmlPath = path.resolve(standbyRoot, entry.name, 'index.html');
        if (fs.existsSync(htmlPath)) {
          inputs[`standby/${entry.name}`] = htmlPath;
        }
      }
    }
  }

  return inputs;
}

function copyConceptGalleryPlugin() {
  return {
    name: 'copy-concept-gallery',
    closeBundle() {
      const src = path.resolve(__dirname, 'concept-gallery');
      const dst = path.resolve(__dirname, 'dist', 'concept-gallery');
      if (!fs.existsSync(src)) return;
      fs.mkdirSync(dst, { recursive: true });
      for (const file of ['index.html', 'montage.html', 'manifest.json']) {
        const from = path.join(src, file);
        if (fs.existsSync(from)) fs.copyFileSync(from, path.join(dst, file));
      }
      const imagesSrc = path.join(src, 'images');
      if (fs.existsSync(imagesSrc)) {
        fs.cpSync(imagesSrc, path.join(dst, 'images'), { recursive: true });
      }
      const beatsSrc = path.join(src, 'assets', 'beats.json');
      if (fs.existsSync(beatsSrc)) {
        fs.mkdirSync(path.join(dst, 'assets'), { recursive: true });
        fs.copyFileSync(beatsSrc, path.join(dst, 'assets', 'beats.json'));
      }
      const mp4Src = path.join(src, 'out', 'codevember-concepts-montage.mp4');
      if (fs.existsSync(mp4Src)) {
        fs.mkdirSync(path.join(dst, 'out'), { recursive: true });
        fs.copyFileSync(mp4Src, path.join(dst, 'out', 'codevember-concepts-montage.mp4'));
      }
    },
  };
}

export default defineConfig({
  appType: 'mpa',
  plugins: [copyConceptGalleryPlugin()],
  build: {
    target: 'esnext',
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      input: discoverMpaInputs(__dirname),
    },
  },
});
