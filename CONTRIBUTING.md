# Contributing to wandb senpai

## Contributions 

Only repository collaborators can open pull requests. Report bugs or suggest changes through [GitHub Issues](https://github.com/wandb/senpai/issues).

When suggesting improvements to the main autoresearch loop, please share wandb links or other evidence in the issue if possible :)

## Contributors Licence Agreement - CLA

We ask that you sign our CLA when pushing code to this project. Post the following as a `comment` in your PR:

```
I have read the CLA Document and I hereby sign the CLA
```

## License headers
<!--- REUSE-IgnoreStart -->

Source code should contain an SPDX-style license header, reflecting:
- Year & Copyright owner
- SPDX License identifier `SPDX-License-Identifier: Apache-2.0`
- Package Name: `SPDX-PackageName: senpai`

This can be partially automated with [FSFe REUSE](https://reuse.software/dev/#tool)
```shell
reuse annotate --license Apache-2.0 --copyright 'CoreWeave, Inc.'  --year 2026 --template default_template --skip-existing $FILE
```

Blindly adding the headers to every file without review risks assigning the
wrong copyright owner! You should endeavor to understand who owns
contributions!

- The Senpai source is licensed under the Apache-2.0 license to protect the
  rights of all parties.

Licensing state & SPDX bill-of-materials (BOM) can be valiated & generated with:
```shell
reuse lint
reuse spdx
```

<!--- REUSE-IgnoreEnd -->
