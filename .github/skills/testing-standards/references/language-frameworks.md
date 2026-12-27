# Language Framework Patterns

Apply the same 3-tier hierarchy, GIVEN/WHEN/THEN structure, substitution vs. call-contract spying rules, table-driven matrices, and deterministic teardown across every language in the stack.

## TypeScript / JavaScript — Browser E2E (`Playwright`)

- **Runner**: `@playwright/test` (`npx playwright test`), configured in `playwright.config.ts` with `baseURL` and a `webServer` that starts the app.
- **Location & naming**: `tests/e2e/<module>/<flow>.spec.ts`, one file per user flow.
- **Locators & assertions**: Find elements by role, label or text (`getByRole`, `getByLabel`, `getByText`), never by CSS or XPath. Use web-first assertions (`await expect(locator).toBeVisible()`), which wait on their own; never `page.waitForTimeout()`.
- **Isolation**: Every test gets a fresh browser context. Log in once in a setup project and reuse the session with `storageState`, instead of logging in through the UI in every test.
- **Grouping & matrices**: `test.describe("<flow>", ...)`, with a `for...of` loop over a case table for valid/invalid matrices (Playwright has no `test.each`).
- **Substitution vs. spying**: Use `page.route()` to fake network responses, `page.clock` to control time, and `context.addInitScript()` to set browser globals. Use `page.waitForRequest()`, or record requests in a `page.route()` handler, only when asserting what was sent.
- **Teardown**: Put setup and cleanup in custom fixtures (`test.extend`) around `await use(...)`, or in `test.afterEach`. Enable `trace: 'on-first-retry'` so CI failures can be replayed.

```ts
import { expect, test } from '@playwright/test';

test.describe('login', () => {
  test('sends a logged-out visitor to the login page', async ({ page }) => {
    // GIVEN a visitor without a session

    // WHEN they open a protected page
    await page.goto('/');

    // THEN they land on the login page
    await expect(page).toHaveURL(/\/login/);
  });

  for (const { label, email, password } of [
    { label: 'an unknown email', email: 'missing@example.com', password: 'wrong' },
    { label: 'a wrong password', email: 'user@example.com', password: 'wrong' },
  ]) {
    test(`shows the same generic error for ${label}`, async ({ page }) => {
      // GIVEN the login API rejects the credentials
      await page.route('**/api/auth/login', (route) =>
        route.fulfill({ status: 401, json: { error: 'Invalid credentials' } }));
      await page.goto('/login');

      // WHEN the visitor submits the form
      await page.getByLabel('Email').fill(email);
      await page.getByLabel('Password').fill(password);
      await page.getByRole('button', { name: 'Sign in' }).click();

      // THEN a generic error is shown
      await expect(page.getByRole('alert')).toContainText('Invalid credentials');
    });
  }
});
```

## TypeScript / JavaScript — Unit & Component (`node:test`)

- **Runner**: Node's built-in test runner (`node:test`) with `node:assert/strict`. Follow the repository's existing runner if it already uses another one.
- **Loading TypeScript & components**: Load modules through the repository's TypeScript loader (e.g., `loadTypeScriptModule(path, mocks)`). Render React components to HTML with `renderToStaticMarkup` from `react-dom/server` and assert on the markup.
- **Grouping & matrices**: `describe("<UnitName>", ...)`, with a `for...of` loop over a case table for valid/invalid matrices.
- **Substitution vs. spying**: Use dependency injection, local fakes, or module mocks passed to the loader for substitution. Use `mock.fn()` or `t.mock.method()` only when asserting call counts or arguments (`fn.mock.callCount()`, `fn.mock.calls[0].arguments`).
- **Errors**: `assert.throws(fn, /message/)` and `await assert.rejects(promise, /message/)`.
- **Teardown**: Mocks created with `t.mock` are restored automatically after the test. Restore global mocks with `afterEach(() => mock.restoreAll())`, and remove temp dirs in `try / finally` or `t.after()`.

```js
const assert = require('node:assert/strict');
const { describe, test } = require('node:test');

describe('normalizeTag', () => {
  for (const [raw, expected] of [[' alpha ', 'ALPHA'], ['beta', 'BETA']]) {
    test(`trims and uppercases "${raw}" to "${expected}"`, () => {
      // GIVEN a raw tag string
      const input = raw;

      // WHEN normalizing the tag
      const result = normalizeTag(input);

      // THEN it matches the expected uppercase value
      assert.equal(result, expected);
    });
  }

  for (const invalid of ['', '   ']) {
    test(`throws on empty input "${invalid}"`, () => {
      // GIVEN an empty or whitespace-only tag

      // WHEN / THEN normalizing throws a descriptive error
      assert.throws(() => normalizeTag(invalid), /must not be empty/i);
    });
  }
});
```

## SQL / PostgreSQL / Supabase (`pgTAP`)

- **Runner**: `pg_prove` running `pgTAP` `.sql` test files under `tests/unit/sql/` or `tests/integration/sql/`.
- **Isolation & teardown**: Wrap every test file in `BEGIN;` ... `SELECT * FROM finish(); ROLLBACK;` so seeded rows and schema side effects never leak.
- **Error assertions**: Use `throws_ok(...)` with SQLSTATE and error message matching.

```sql
BEGIN;
SELECT plan(2);

-- GIVEN a valid user row seeded inside the transaction
INSERT INTO app.users (id, email) VALUES (1, 'alice@example.com');

-- WHEN / THEN querying returns the expected row and duplicate email fails
SELECT is(
  (SELECT email FROM app.users WHERE id = 1),
  'alice@example.com',
  'Valid user row should be persisted with expected email'
);

SELECT throws_ok(
  $$ INSERT INTO app.users (id, email) VALUES (2, 'alice@example.com') $$,
  '23505',
  NULL,
  'Duplicate email should raise unique_violation (23505)'
);

SELECT * FROM finish();
ROLLBACK;
```

## Windows PowerShell / Batch (`Pester`)

- **Runner**: `Pester` v5+ (`Invoke-Pester`) under `tests/unit/` and `tests/integration/`.
- **Grouping & matrices**: `Describe` / `Context` / `It -ForEach @(...)`.
- **Substitution vs. spying**: `Mock <Cmd> { ... }` for substitution; `Should -Invoke <Cmd> -Times N -Exactly` when asserting call contracts.
- **Teardown**: Use `BeforeEach` / `AfterEach` and `$TestDrive` (Pester's automatic per-block temp directory).

```powershell
Describe 'Invoke-NormalizeName' {
    It 'returns trimmed uppercase value for "<Raw>"' -ForEach @(
        @{ Raw = ' alpha '; Expected = 'ALPHA' }
        @{ Raw = 'beta';    Expected = 'BETA'  }
    ) {
        # GIVEN a raw input string

        # WHEN normalizing the value
        $result = Invoke-NormalizeName -Value $Raw

        # THEN it matches the expected value
        $result | Should -BeExactly $Expected
    }

    It 'throws when input is empty or whitespace' {
        # GIVEN a whitespace-only string
        # WHEN / THEN invoking throws a descriptive error
        { Invoke-NormalizeName -Value '   ' } | Should -Throw '*must not be empty*'
    }
}
```
