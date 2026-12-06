/*
 * src/bind_decays.cc
 *
 * HadronDecayer: the C++ backend of jetscape.decays (decay-history plan, Phase A step 2;
 * branch decay_hist_hepmc3).  It does the mechanics only, on the Pythia libJetScape links:
 * hand hadrons to Pythia, decay them, read the record back.  All policy (which level,
 * which species, seeds, masses, holes) stays in python/jetscape/decays.py.
 *
 * It repeats the pythia8-module backend (_PythiaBackend.run) step by step, so the same
 * Pythia version, settings and seeds give the same output: per input, in its own event,
 *   rndm.init(seed_i); append(id, 81, 0, 0, px, py, pz, E, m), and with vertices
 *   vProd(x, y, z, t) [mm] and tau(tau0 * rndm.exp()); next().
 * The per-hadron seeds come from jetscape.decays.hadron_seeds (sample seed, pid, momentum).
 *
 *   d = HadronDecayer(settings, tau0_max_mm)
 *   d.decays(pid) -> bool          Pythia decays this species under the settings
 *   d.m0(pid) -> float
 *   d.run(pid, p, m, x, seeds, vertices) -> (pid, mother, final, p, x, x_decay)
 *       record rows: the inputs first (mother -1), then the products (mother = record row
 *       of the mother); p = (E, px, py, pz) GeV; x, x_decay = (t, x, y, z) fm, or None
 *       without vertices.
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Pythia8/Pythia.h"

namespace py = pybind11;

namespace {

constexpr double kFmToMm = 1e-12;  // Pythia's vertices are in mm, the hadron files' in fm

// SplitMix64 as Pythia's random engine, reseeded per hadron by setting s (a few ns, where
// Pythia's own Rndm::init costs ~40 us).  jetscape.decays' Python backend has the same
// engine: flat() = the top 53 bits of the next output, zero skipped.
class SplitMixEngine : public Pythia8::RndmEngine {
 public:
  uint64_t s = 0;
  double flat() override {
    for (;;) {
      s += 0x9E3779B97F4A7C15ULL;
      uint64_t z = s;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      z ^= z >> 31;
      const double u = static_cast<double>(z >> 11) * 0x1.0p-53;
      if (u > 0.0)
        return u;
    }
  }
};

class HadronDecayer {
 public:
  HadronDecayer(const std::vector<std::string> &settings, double tau0_max_mm)
      : pythia_("", false), tau0_max_(tau0_max_mm),
        engine_(std::make_shared<SplitMixEngine>()) {
    pythia_.setRndmEnginePtr(engine_);
    for (const auto &s : settings)
      if (!pythia_.readString(s))
        throw std::invalid_argument("Pythia rejected the setting '" + s + "'");
    if (!pythia_.init())
      throw std::runtime_error("Pythia's initialization for decays failed");
  }

  double version() { return pythia_.parm("Pythia:versionNumber"); }

  bool decays(int pid) {
    auto &pd = pythia_.particleData;
    if (!pd.isParticle(pid))
      return false;
    return pd.canDecay(pid) && pd.mayDecay(pid) && pd.tau0(pid) <= tau0_max_;
  }

  double m0(int pid) { return pythia_.particleData.m0(pid); }

  py::tuple run(py::array_t<int, py::array::c_style | py::array::forcecast> pid,
                py::array_t<double, py::array::c_style | py::array::forcecast> p,
                py::array_t<double, py::array::c_style | py::array::forcecast> m,
                py::array_t<double, py::array::c_style | py::array::forcecast> x,
                py::array_t<long long, py::array::c_style | py::array::forcecast> seeds,
                bool vertices) {
    const auto n = pid.shape(0);
    if (p.ndim() != 2 || p.shape(0) != n || p.shape(1) != 4 || m.shape(0) != n ||
        x.ndim() != 2 || x.shape(0) != n || x.shape(1) != 4 || seeds.shape(0) != n)
      throw std::invalid_argument("run: pid (n,), p (n, 4), m (n,), x (n, 4), seeds (n,)");
    auto ip = pid.unchecked<1>();
    auto pp = p.unchecked<2>();
    auto mm = m.unchecked<1>();
    auto xx = x.unchecked<2>();
    auto ss = seeds.unchecked<1>();

    struct Row {
      int id;
      long long mother;
      bool final;
      double p[4], x[4], xd[4];
    };
    auto fill = [](const Pythia8::Particle &q, long long mother) {
      Row r{q.id(), mother, q.isFinal(),
            {q.e(), q.px(), q.py(), q.pz()},
            {q.tProd() / kFmToMm, q.xProd() / kFmToMm, q.yProd() / kFmToMm,
             q.zProd() / kFmToMm},
            {q.tDec() / kFmToMm, q.xDec() / kFmToMm, q.yDec() / kFmToMm,
             q.zDec() / kFmToMm}};
      return r;
    };
    std::vector<Row> inputs, prods;
    inputs.reserve(n);
    prods.reserve(3 * n);
    Pythia8::Event &ev = pythia_.event;
    auto &pd = pythia_.particleData;
    auto &rndm = pythia_.rndm;
    int failed = 0;
    {
      py::gil_scoped_release release;
      // each hadron in its own event with its own seed: its decay depends only on itself
      for (py::ssize_t i = 0; i < n && !failed; ++i) {
        engine_->s = static_cast<uint64_t>(ss(i));   // this hadron's own random stream
        ev.reset();
        const int k = ev.append(ip(i), 81, 0, 0, pp(i, 1), pp(i, 2), pp(i, 3), pp(i, 0),
                                mm(i));
        if (vertices) {
          ev[k].vProd(xx(i, 1) * kFmToMm, xx(i, 2) * kFmToMm, xx(i, 3) * kFmToMm,
                      xx(i, 0) * kFmToMm);
          ev[k].tau(pd.tau0(ip(i)) * rndm.exp());
        }
        if (!pythia_.next()) {
          failed = ip(i) ? ip(i) : 1;
          break;
        }
        inputs.push_back(fill(ev[1], -1));
        const long long base = n + static_cast<long long>(prods.size());
        for (int j = 2; j < ev.size(); ++j) {
          const int m1 = ev[j].mother1();
          prods.push_back(fill(ev[j], m1 == 1 ? i : base + m1 - 2));
        }
      }
    }
    if (failed)
      throw std::runtime_error("Pythia failed to decay a " + std::to_string(failed));

    const py::ssize_t nr = static_cast<py::ssize_t>(inputs.size() + prods.size());
    py::array_t<int> r_pid(nr);
    py::array_t<long long> r_mother(nr);
    py::array_t<bool> r_final(nr);
    py::array_t<double> r_p({nr, py::ssize_t(4)});
    py::array_t<double> r_x({nr, py::ssize_t(4)}), r_xd({nr, py::ssize_t(4)});
    auto a_pid = r_pid.mutable_unchecked<1>();
    auto a_mot = r_mother.mutable_unchecked<1>();
    auto a_fin = r_final.mutable_unchecked<1>();
    auto a_p = r_p.mutable_unchecked<2>();
    auto a_x = r_x.mutable_unchecked<2>();
    auto a_xd = r_xd.mutable_unchecked<2>();
    for (py::ssize_t r = 0; r < nr; ++r) {
      const Row &w = r < static_cast<py::ssize_t>(inputs.size())
                         ? inputs[r]
                         : prods[r - inputs.size()];
      a_pid(r) = w.id;
      a_mot(r) = w.mother;
      a_fin(r) = w.final;
      for (int c = 0; c < 4; ++c) {
        a_p(r, c) = w.p[c];
        a_x(r, c) = w.x[c];
        a_xd(r, c) = w.xd[c];
      }
    }
    if (!vertices)
      return py::make_tuple(r_pid, r_mother, r_final, r_p, py::none(), py::none());
    return py::make_tuple(r_pid, r_mother, r_final, r_p, r_x, r_xd);
  }

 private:
  Pythia8::Pythia pythia_;
  double tau0_max_;
  std::shared_ptr<SplitMixEngine> engine_;
};

}  // namespace

void bind_decays(py::module_ &m) {
  py::class_<HadronDecayer>(m, "HadronDecayer", R"doc(
The C++ backend of jetscape.decays: decays hadrons on libJetScape's Pythia with the given
settings and records mothers.  Same steps as the pythia8-module backend, so the same
Pythia version, settings, seed and input order give the same output.  Use it through
jetscape.decays.Decayer, which picks it when pyjetscape_core is importable.)doc")
      .def(py::init<const std::vector<std::string> &, double>(), py::arg("settings"),
           py::arg("tau0_max_mm"))
      .def_property_readonly("version", &HadronDecayer::version,
                             "Pythia's version number (8.312 ...)")
      .def("decays", &HadronDecayer::decays, py::arg("pid"),
           "Whether Pythia decays this species under the settings and tau0 cut")
      .def("m0", &HadronDecayer::m0, py::arg("pid"), "Pythia's nominal mass [GeV]")
      .def("run", &HadronDecayer::run, py::arg("pid"), py::arg("p"), py::arg("m"),
           py::arg("x"), py::arg("seeds"), py::arg("vertices") = true,
           "Decay the rows (all must decay), each in its own Pythia event with its own seed "
           "(seeds, one per row): returns (pid, mother, final, p, x, x_decay) for the "
           "record, inputs first; x, x_decay in fm, None without vertices");
}
