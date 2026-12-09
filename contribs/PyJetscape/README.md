# PyJetscape has moved

PyJetscape, the Python bindings and the Pythonic layer, is GLACIER's **pyglacier** now: the
`python/` folder of the [glacier repository](https://github.com/glacier-hic/glacier), built
in X-SCAPE's tree by `tools/glacier build`. `import jetscape` keeps working through a shim.
Its production drivers are glacier's `production/`, its examples `examples/`, its tests
`tests/pyglacier/`.

- `PyFNOHydro` and the FNO's tensor helpers: [`../PyFNOHydro`](../PyFNOHydro/README.md)
  (`pip install -e ".[fno]"` in a clone of this repository; it is not on PyPI).
- The analyses: [glacier-analysis](https://github.com/glacier-hic/glacier-analysis).
- The last copy in this repository is js-contrib's release
  [v1.9](https://github.com/glacier-hic/glacier-contrib/tree/v1.9/contribs/PyJetscape).
