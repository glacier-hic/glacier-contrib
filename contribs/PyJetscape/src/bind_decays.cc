/*
 * src/bind_decays.cc
 *
 * HadronDecayer: the C++ backend of jetscape.decays (decay-history plan, Phase A step 2;
 * branch decay_hist_hepmc3).  It does the mechanics only, on the Pythia libJetScape links:
 * hand hadrons to Pythia, decay them, read the record back.  All policy (which level,
 * which species, seeds, masses, holes) stays in python/jetscape/decays.py.
 *
 * It repeats the pythia8-module backend (_PythiaBackend.run) step by step, so the same
 * Pythia version, settings, seed and input order give the same output:
 *   rndm.init(seed); per input: append(id, 81, 0, 0, px, py, pz, E, m), and with vertices
 *   vProd(x, y, z, t) [mm] and tau(tau0 * rndm.exp()); then next().
 *
 *   d = HadronDecayer(settings, tau0_max_mm)
 *   d.decays(pid) -> bool          Pythia decays this species under the settings
 *   d.m0(pid) -> float
 *   d.run(pid, p, m, x, seed, vertices) -> (pid, mother, final, p, x, x_decay)
 *       record rows: the inputs first (mother -1), then the products (mother = record row
 *       of the mother); p = (E, px, py, pz) GeV; x, x_decay = (t, x, y, z) fm, or None
 *       without vertices.
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "Pythia8/Pythia.h"

namespace py = pybind11;

namespace {

constexpr double kFmToMm = 1e-12;  // Pythia's vertices are in mm, the hadron files' in fm

class HadronDecayer {
 public:
  HadronDecayer(const std::vector<std::string> &settings, double tau0_max_mm)
      : pythia_("", false), tau0_max_(tau0_max_mm) {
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
                long seed, bool vertices) {
    const auto n = pid.shape(0);
    if (p.ndim() != 2 || p.shape(0) != n || p.shape(1) != 4 || m.shape(0) != n ||
        x.ndim() != 2 || x.shape(0) != n || x.shape(1) != 4)
      throw std::invalid_argument("run: pid (n,), p (n, 4), m (n,), x (n, 4)");
    auto ip = pid.unchecked<1>();
    auto pp = p.unchecked<2>();
    auto mm = m.unchecked<1>();
    auto xx = x.unchecked<2>();

    Pythia8::Event &ev = pythia_.event;
    auto &pd = pythia_.particleData;
    auto &rndm = pythia_.rndm;
    int size = 0;
    {
      py::gil_scoped_release release;
      ev.reset();
      rndm.init(static_cast<int>(seed));
      for (py::ssize_t i = 0; i < n; ++i) {
        const int k = ev.append(ip(i), 81, 0, 0, pp(i, 1), pp(i, 2), pp(i, 3),
                                pp(i, 0), mm(i));
        if (vertices) {
          ev[k].vProd(xx(i, 1) * kFmToMm, xx(i, 2) * kFmToMm, xx(i, 3) * kFmToMm,
                      xx(i, 0) * kFmToMm);
          ev[k].tau(pd.tau0(ip(i)) * rndm.exp());
        }
      }
      if (!pythia_.next())
        size = -1;
      else
        size = ev.size();
    }
    if (size < 0)
      throw std::runtime_error("Pythia failed to decay the event");

    const py::ssize_t nr = size - 1;
    py::array_t<int> r_pid(nr);
    py::array_t<long long> r_mother(nr);
    py::array_t<bool> r_final(nr);
    py::array_t<double> r_p({nr, py::ssize_t(4)});
    auto a_pid = r_pid.mutable_unchecked<1>();
    auto a_mot = r_mother.mutable_unchecked<1>();
    auto a_fin = r_final.mutable_unchecked<1>();
    auto a_p = r_p.mutable_unchecked<2>();
    for (py::ssize_t r = 0; r < nr; ++r) {
      const Pythia8::Particle &q = ev[r + 1];
      a_pid(r) = q.id();
      a_mot(r) = (r < n) ? -1 : q.mother1() - 1;
      a_fin(r) = q.isFinal();
      a_p(r, 0) = q.e();
      a_p(r, 1) = q.px();
      a_p(r, 2) = q.py();
      a_p(r, 3) = q.pz();
    }
    if (!vertices)
      return py::make_tuple(r_pid, r_mother, r_final, r_p, py::none(), py::none());

    py::array_t<double> r_x({nr, py::ssize_t(4)}), r_xd({nr, py::ssize_t(4)});
    auto a_x = r_x.mutable_unchecked<2>();
    auto a_xd = r_xd.mutable_unchecked<2>();
    for (py::ssize_t r = 0; r < nr; ++r) {
      const Pythia8::Particle &q = ev[r + 1];
      a_x(r, 0) = q.tProd() / kFmToMm;
      a_x(r, 1) = q.xProd() / kFmToMm;
      a_x(r, 2) = q.yProd() / kFmToMm;
      a_x(r, 3) = q.zProd() / kFmToMm;
      a_xd(r, 0) = q.tDec() / kFmToMm;
      a_xd(r, 1) = q.xDec() / kFmToMm;
      a_xd(r, 2) = q.yDec() / kFmToMm;
      a_xd(r, 3) = q.zDec() / kFmToMm;
    }
    return py::make_tuple(r_pid, r_mother, r_final, r_p, r_x, r_xd);
  }

 private:
  Pythia8::Pythia pythia_;
  double tau0_max_;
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
           py::arg("x"), py::arg("seed"), py::arg("vertices") = true,
           "Decay the rows (all must decay): returns (pid, mother, final, p, x, x_decay) "
           "for the record, inputs first; x, x_decay in fm, None without vertices");
}
