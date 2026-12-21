// @ts-check
// Docusaurus 3.10 doc book, made by /oracle-write-doc-book.
// The chapters are NOT copied: the docs plugin reads ../[0-9][0-9]-*.md in place,
// so the PDF (make pdf) and this site always render the same files.

import path from 'node:path';
import {themes as prismThemes} from 'prism-react-renderer';

// ── BOOK: filled in by init-site.py. Edit here; nothing below needs to change. ──
const BOOK = {
  title: "rasi-web: อ่านผังดวงไทยในเบราว์เซอร์",
  tagline: "แอปเว็บโอเพนซอร์สที่อ่านผังดวงจากรูป ด้วย YOLO สองตัวกับฟ้าจริง ทั้งหมดในเบราว์เซอร์ ไม่มีเซิร์ฟเวอร์",
  proofLine: "ทุกคำสั่งรันจริง ทุกภาพคือหน้าจอเว็บจริง — 2026-12-21", // under the cover buttons; '' hides it
  spineSub: 'ocr Oracle (AI) · 2026-12-21', // 3D book spine subtitle; set it after init (e.g. 'DustBoy-BLE Oracle · 2026-12-08')
  footer: "เขียนโดย ocr Oracle (AI ไม่ใช่คน) · AI-generated · โค้ดและหนังสือ AGPL-3.0",
  port: 3417,
  locale: "th", // 'th' = Thai UI + Thai search, 'en' = English
  prefaceFile: "00-preface.md", // becomes the home page '/'
  pdfName: "book.pdf", // download name for ../book.pdf
  hasLogo: false, // static/img/brand-mark*.png + favicon, from scripts/brand.py
};
const TH = BOOK.locale === 'th';

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: BOOK.title,
  tagline: BOOK.tagline,
  ...(BOOK.hasLogo && {
    favicon: 'img/favicon.png',
    headTags: [
      {tagName: 'link', attributes: {rel: 'apple-touch-icon', href: '/img/apple-touch-icon.png'}},
    ],
  }),

  future: {
    v4: true, // as the 3.10 classic template; needs @docusaurus/faster
  },

  // Public: GitHub Pages serves the app at /rasi-web/ and this book at /rasi-web/book/.
  url: 'https://soul-brews-studio.github.io',
  baseUrl: '/rasi-web/book/',
  trailingSlash: true,
  noIndex: false,

  onBrokenLinks: 'throw',

  // Read by src/components/HomeBanner (the cover on the home page).
  customFields: {
    proofLine: BOOK.proofLine,
    pdfName: BOOK.pdfName,
    spineSub: BOOK.spineSub || '', // small text on the 3D book's spine, e.g. '<Oracle> · YYYY-MM-DD'
    readLabel: TH ? 'เริ่มอ่าน' : 'Start reading',
    pdfLabel: TH ? 'ดาวน์โหลด PDF' : 'Download PDF',
    tocLabel: TH ? 'สารบัญ' : 'Contents',
  },

  markdown: {
    // .md stays CommonMark (the chapters are plain Markdown shared with the PDF build);
    // only .mdx would be parsed as MDX.
    format: 'detect',
    // The preface is the home page (slug '/'). Set here, not in the file: the same file feeds the PDF.
    parseFrontMatter: async (params) => {
      const result = await params.defaultParseFrontMatter(params);
      if (path.basename(params.filePath) === BOOK.prefaceFile) {
        result.frontMatter.slug = '/';
      }
      return result;
    },
    hooks: {
      onBrokenMarkdownLinks: 'throw',
      onBrokenMarkdownImages: 'throw',
    },
  },

  // Docusaurus ships no Thai theme strings; ours live in i18n/th/code.json.
  i18n: {
    defaultLocale: BOOK.locale,
    locales: [BOOK.locale],
  },

  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          path: '..', // the book directory
          include: ['[0-9][0-9]-*.md'], // chapters only: not README, BRIEF, OUTLINE, FIX-RULES
          routeBasePath: '/', // docs-only mode: the sidebar is on every page
          sidebarPath: './sidebars.js',
        },
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      }),
    ],
  ],

  themes: [
    [
      // Offline search: the index is built into build/ and searched in the browser.
      // Ask AI stays off (no askAi option, open-ask-ai not installed): nothing is sent.
      '@easyops-cn/docusaurus-search-local',
      /** @type {import('@easyops-cn/docusaurus-search-local').PluginOptions} */
      ({
        // Exactly ['th']: only then does the browser cut Thai queries into words (wordcut),
        // the same way the index is cut. With ['en', 'th'] a Thai query is one whole token.
        // Thai also needs patches/lunr-languages+1.22.0.patch (applied on npm ci).
        language: TH ? ['th'] : ['en'],
        docsRouteBasePath: '/',
        indexBlog: false,
        indexPages: false,
        hashed: false, // hashing walks docsDir; ours is '..', which holds site/node_modules
        highlightSearchTermsOnTargetPage: true,
        explicitSearchResultPath: true,
        // Results align left only above 996px: the sidebar box opens rightward on desktop,
        // while the phone navbar box (right side) keeps right alignment.
        searchBarPosition: 'left',
        // noIndex puts <meta name=robots content=noindex> on every page, and this plugin
        // skips such pages. Keep noindex for crawlers, still build the local index.
        forceIgnoreNoIndex: true,
      }),
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      colorMode: {
        respectPrefersColorScheme: true,
      },
      docs: {
        sidebar: {hideable: true},
      },
      tableOfContents: {
        minHeadingLevel: 2,
        maxHeadingLevel: 3,
      },
      navbar: {
        title: BOOK.title,
        ...(BOOK.hasLogo && {
          // A dark logo can vanish on the dark navbar: brand.py puts it on a white tile there.
          logo: {
            alt: BOOK.title,
            src: 'img/brand-mark.png',
            srcDark: 'img/brand-mark-dark.png',
            height: 32,
          },
        }),
        items: [
          // On desktop the search box sits in the sidebar (src/theme/DocSidebar).
          // Phones have no sidebar column, so they keep this navbar one (hidden >= 997px in custom.css).
          {href: 'https://soul-brews-studio.github.io/rasi-web/', label: 'เปิดแอป', position: 'right'},
          {href: 'https://github.com/Soul-Brews-Studio/rasi-web', label: 'โค้ด (AGPL-3.0)', position: 'right'},
          {type: 'search', position: 'right', className: 'navbar-search--mobile'},
        ],
      },
      footer: {
        style: 'dark',
        copyright: BOOK.footer,
      },
      prism: {
        theme: prismThemes.github,
        darkTheme: prismThemes.dracula,
        // Measured: prism-react-renderer 2 bundles 50 languages, sql and json but not bash.
        additionalLanguages: ['bash'],
      },
    }),
};

export default config;
