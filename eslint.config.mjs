import js from '@eslint/js';
import globals from 'globals';

export default [
  {
    files: ['frontend/**/*.{jsx,mjs}', 'tests/*.cjs', 'eslint.config.mjs'],
    rules: {
      ...js.configs.recommended.rules,
      curly: 'error',
      eqeqeq: ['error', 'always', {null: 'ignore'}],
      'no-var': 'error',
      'one-var': ['error', 'never'],
      'prefer-const': 'error',
      'sort-imports': ['error', {ignoreDeclarationSort: true}],
    },
  },
  {
    files: ['frontend/**/*.{jsx,mjs}'],
    languageOptions: {
      globals: globals.browser,
      parserOptions: {ecmaFeatures: {jsx: true}},
    },
  },
  {
    files: ['tests/*.cjs'],
    // Browser callbacks run in Playwright's page context.
    languageOptions: {globals: {...globals.node, ...globals.browser}},
  },
];
