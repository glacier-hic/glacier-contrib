# Contributing to glacier-contrib

## Interface contract

Each contrib must:

1. **Inherit** from a JETSCAPE base class
   (`FluidDynamics`, `InitialState`, `JetEnergyLossModule<T>`, etc.)
2. **Implement** `InitTask()` and `ExecuteTask()` (or `DoEnergyLoss()` etc.)
3. **Register** with the static factory:
   ```cpp
   // In MyModule.h (private section)
   static RegisterJetScapeModule<MyModule> reg;

   // In MyModule.cc
   RegisterJetScapeModule<MyModule> MyModule::reg("MyModule");
   ```
4. **Provide** a per-contrib `CMakeLists.txt` that:
   - Uses `${JetScape_INCLUDE_DIRS}` for include paths (set by the top-level CMakeLists)
   - Links against `JetScape`
   - Defaults `BUILD_<CONTRIB>=OFF`

## Directory layout

```
contribs/
  MyContrib/
    CMakeLists.txt
    src/
      MyModule.cc
      MyModule.h
    config/
      example.xml
    example/
      CMakeLists.txt
      myExample.cc
    README.md
```

## Registering the module in XML

Once built and linked (via `add_subdirectory` or `LD_PRELOAD`), the module is
available in any JETSCAPE config XML under its registered name, e.g.:

```xml
<Hydro>
  <MyModule>
    <name>MyModule</name>
  </MyModule>
</Hydro>
```

### Every tag needs a default in X-SCAPE's main XML

At `Init()`, X-SCAPE compares every tag of the user XML with `config/jetscape_main.xml` and
**stops the process** (`exit(-1)`, after one `JSWARN`) on a tag the main XML lacks. A C++
module that reads parameters (`GetXMLElement*`) therefore needs default blocks for its name
and every parameter in `config/jetscape_main.xml`, in the section of its stage (`<IS>`,
`<Hard>`, `<Hydro>`, ...): a pull request to X-SCAPE's `contrib` branch, which GLACIER's
X-SCAPE (`glacier` branch: `contrib` plus the build hook) follows. FnoHydro's `<FNO>` and
`<FNOROOIN>` blocks there are an example. List the blocks in the contrib's `README.md` too, for
older X-SCAPE checkouts. A Python module needs no edit: registering it gives the defaults,
added to the main XML in memory.

## Releases and versions

glacier-contrib carries GLACIER's version number: `version` in `pyproject.toml` is the
GLACIER release it goes with (`X.Y.Z.dev0` in between), and the tag `glacier-vX.Y.Z` on the
`glacier` branch marks the commit that GLACIER `vX.Y.Z` pins in its manifest
(`glacier.lock.toml`). The plain tags (`v0.1-alpha` to `v1.9`) and the branch `main` are
js-contrib's, up to its last release.
