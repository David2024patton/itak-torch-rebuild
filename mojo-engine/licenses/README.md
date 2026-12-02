# Third-party licenses

Why this folder exists, in plain words: this engine uses code and
data from other projects. Each of those projects carries its own
license, and the license is the permission slip for the use. This
folder keeps the permission slips inside the tree, next to a ledger
of what was taken, so the tree complies with every license it
relies on.

## The rule

Every piece of third-party code or data that enters this tree
lands with two things, in the same commit:

1. The source's license text, as a file in this folder, named for
   its source (for example `modular-apache-2.0.txt`).
2. A row in IMPORTS.md, the ledger: source, license, upstream
   location, version or commit, what we use, and where it lives
   in this tree.

No import lands without both. If the license text is not in this
folder and the row is not in the ledger, the import is not in
the tree.

## Imports and references are different rows

IMPORTS.md keeps two tables. Imports are code or data this tree
actually takes in and depends on. References are projects we read,
measure against, or follow a file format from, without taking
their code or data in. References are listed so the debt stays
visible; a reference becomes an import the day any of its code or
data lands, and a planned import is marked PLANNED in the ledger
until that day.

## Keeping it current

When an import's version or commit changes, its ledger row changes
in the same commit, and the license text file is refreshed if the
upstream license changed. When an import leaves the tree, its row
and its license file leave with it.
