/*******************************************************************************
 * bind_liquefier.cc
 *
 * Binds the jet-source ("liquefier") layer so a Python hydro can consume the droplets
 * that Matter/LBT deposit:
 *
 *   Droplet         value object: Milne position (tau,x,y,eta) + Cartesian momentum (E,px,py,pz)
 *   LiquefierBase   the droplet list, plus droplets_numpy()/add_droplets_numpy()
 *   CausalLiquefier the causal-diffusion kernel, both constructors
 *
 * Droplets are produced centrally by the framework -- JetEnergyLoss::DoExecTime() calls
 * liquefier->add_hydro_sources(pIn, pOut) (JetEnergyLoss.cc:374-377) -- not by Matter or LBT
 * themselves.  So all a Python hydro has to do is read the list out after energy loss.
 *
 * The (M,8) column order of droplets_numpy() is
 *     tau, x, y, eta, E, px, py, pz
 * which is Droplet::xmu ++ Droplet::pmu as filled by LiquefierBase::add_hydro_sources
 * (LiquefierBase.cc:200-225), and is byte-for-byte the column order of
 * fast_data.liquefier.droplets.COLUMNS.  No conversion is needed on either side.
 *
 * With X-SCAPE's XSCAPE_DROPLET_FLUID, each droplet also carries the background fluid
 * where it was made: droplet_fluid_numpy() gives it as (M, 4) = (vx, vy, vz, e), lab
 * Cartesian velocity and energy density (e < 0: not looked up), and add_droplets_numpy()
 * takes (M, 12) = both side by side.
 ******************************************************************************/

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <array>
#include <memory>

#include "LiquefierBase.h"
#include "CausalLiquefier.h"

namespace py = pybind11;
using namespace Jetscape;

//: droplets_numpy() / add_droplets_numpy() column order
static const char *kDropletColumns[8] = {"tau", "x", "y", "eta", "E", "px", "py", "pz"};
//: droplet_fluid_numpy() column order
static const char *kFluidColumns[4] = {"vx", "vy", "vz", "e"};

// ── PyLiquefierBase: a liquefier written in Python ──────────────────────────
// Override smearing_kernel(tau, x, y, eta, droplet) -> [j^tau, j^x, j^y, j^eta]
// (the source of one droplet at a point) and, as needed, the deposition hooks.
// FluidDynamics.add_a_liquefier / JetEnergyLoss.add_a_liquefier take it.
class PyLiquefierBase : public LiquefierBase,
                        public py::trampoline_self_life_support {
public:
  using LiquefierBase::LiquefierBase;

  void smearing_kernel(Jetscape::real tau, Jetscape::real x, Jetscape::real y,
                       Jetscape::real eta, const Droplet drop_i,
                       std::array<Jetscape::real, 4> &jmu) const override {
    py::gil_scoped_acquire gil;
    py::function ov = py::get_override(static_cast<const LiquefierBase *>(this),
                                       "smearing_kernel");
    if (!ov) {
      jmu = {0, 0, 0, 0};
      return;
    }
    auto v = ov(tau, x, y, eta, drop_i).cast<std::vector<double>>();
    if (v.size() != 4)
      throw py::value_error("smearing_kernel must return 4 values (j^mu)");
    for (int k = 0; k < 4; ++k)
      jmu[k] = v[k];
  }
  bool normalizable_on_grid() const override {
    PYBIND11_OVERRIDE(bool, LiquefierBase, normalizable_on_grid);
  }
  double deposit_time(const Droplet &drop_i) const override {
    PYBIND11_OVERRIDE(double, LiquefierBase, deposit_time, drop_i);
  }
  double deposit_half_width() const override {
    PYBIND11_OVERRIDE(double, LiquefierBase, deposit_half_width);
  }
  void set_hydro_step(double dtau) override {
    PYBIND11_OVERRIDE(void, LiquefierBase, set_hydro_step, dtau);
  }
  void set_late_hydro_step(double dtau_late, double tau_switch) override {
    PYBIND11_OVERRIDE(void, LiquefierBase, set_late_hydro_step, dtau_late,
                      tau_switch);
  }
  double query_time(double tau, double dtau, int k) const override {
    PYBIND11_OVERRIDE(double, LiquefierBase, query_time, tau, dtau, k);
  }
  bool droplet_may_contribute(const Droplet &drop_i, double tau_lo,
                              double tau_hi) const override {
    PYBIND11_OVERRIDE(bool, LiquefierBase, droplet_may_contribute, drop_i,
                      tau_lo, tau_hi);
  }
  void ClearTask() override { PYBIND11_OVERRIDE(void, LiquefierBase, ClearTask); }
};

void bind_liquefier(py::module_ &m) {

  // ── Droplet ───────────────────────────────────────────────────────────────
  py::class_<Droplet>(m, "Droplet",
                      "A unit of four-momentum handed from the jet to the medium.\n"
                      "Position is Milne (tau, x, y, eta); momentum is Cartesian (E, px, py, pz).")
      .def(py::init<>())
      .def(py::init<std::array<Jetscape::real, 4>, std::array<Jetscape::real, 4>>(),
           py::arg("xmu"), py::arg("pmu"))
      .def("get_xmu", &Droplet::get_xmu, "(tau, x, y, eta)")
      .def("get_pmu", &Droplet::get_pmu, "(E, px, py, pz)")
#ifdef XSCAPE_DROPLET_FLUID
      .def("get_vfluid", &Droplet::get_vfluid,
           "The background fluid's velocity (lab Cartesian vx, vy, vz) where the droplet "
           "was made.")
      .def("get_efluid", &Droplet::get_efluid,
           "The background's energy density [GeV/fm^3] there; < 0: not looked up.")
      .def("set_fluid", &Droplet::set_fluid, py::arg("v"), py::arg("e"))
#endif
      .def("__repr__", [](const Droplet &d) {
        auto x = d.get_xmu();
        auto p = d.get_pmu();
        return "<Droplet x=(" + std::to_string(x[0]) + "," + std::to_string(x[1]) + "," +
               std::to_string(x[2]) + "," + std::to_string(x[3]) + ") E=" +
               std::to_string(p[0]) + ">";
      });

  // ── LiquefierBase ─────────────────────────────────────────────────────────
  py::class_<LiquefierBase, PyLiquefierBase, py::smart_holder>(m, "LiquefierBase",
      "Turns what the jet loses to the medium (droplets) into a hydro source. A Python "
      "liquefier subclasses it and overrides smearing_kernel(tau, x, y, eta, droplet) "
      "-> [j^tau, j^x, j^y, j^eta] (and the deposition hooks as needed).")
      .def(py::init<>())
      .def("smearing_kernel",
           [](LiquefierBase &l, double tau, double x, double y, double eta,
              const Droplet &d) {
             std::array<Jetscape::real, 4> j{0, 0, 0, 0};
             l.smearing_kernel(tau, x, y, eta, d, j);
             return std::vector<double>(j.begin(), j.end());
           },
           py::arg("tau"), py::arg("x"), py::arg("y"), py::arg("eta"),
           py::arg("droplet"))
      .def("normalizable_on_grid", &LiquefierBase::normalizable_on_grid)
      .def("deposit_time", &LiquefierBase::deposit_time, py::arg("droplet"))
      .def("deposit_half_width", &LiquefierBase::deposit_half_width)
      .def("set_hydro_step", &LiquefierBase::set_hydro_step, py::arg("dtau"))
      .def("set_late_hydro_step", &LiquefierBase::set_late_hydro_step,
           py::arg("dtau_late"), py::arg("tau_switch"))
      .def("query_time", &LiquefierBase::query_time, py::arg("tau"),
           py::arg("dtau"), py::arg("k"))
      .def("droplet_may_contribute", &LiquefierBase::droplet_may_contribute,
           py::arg("droplet"), py::arg("tau_lo"), py::arg("tau_hi"))
      .def("add_a_droplet", &LiquefierBase::add_a_droplet, py::arg("droplet"))
      .def("get_a_droplet", &LiquefierBase::get_a_droplet, py::arg("idx"))
      .def("get_dropletlist_size", &LiquefierBase::get_dropletlist_size)
      .def("get_dropletlist_total_energy", &LiquefierBase::get_dropletlist_total_energy)
      .def("get_drop_stat", &LiquefierBase::get_drop_stat,
           "pstat of a parton absorbed into the fluid (-11).")
      .def("get_miss_stat", &LiquefierBase::get_miss_stat,
           "pstat of the energy-momentum-conservation filler parton (-13).")
      .def("get_neg_stat", &LiquefierBase::get_neg_stat,
           "pstat of a negative / back-reaction parton (-17).")
      .def("ClearTask", &LiquefierBase::ClearTask,
           "Empty the droplet list. FluidDynamics::ClearTask() is normally what calls this; "
           "a Python hydro that overrides Clear() must call it itself, or droplets "
           "accumulate across events.")
      .def("get_GetHydroCellSignalConnected",
           &LiquefierBase::get_GetHydroCellSignalConnected,
           "True once the framework has wired this liquefier to a hydro. "
           "filter_partons() needs that signal to boost partons into the fluid rest frame.")
      .def_property_readonly_static("COLUMNS", [](py::object) {
        py::tuple t(8);
        for (int i = 0; i < 8; ++i) t[i] = kDropletColumns[i];
        return t;
      }, "Column order of droplets_numpy(): (tau, x, y, eta, E, px, py, pz).")
      // ── numpy bridge ────────────────────────────────────────────────────────
      .def("droplets_numpy",
           [](const LiquefierBase &liq) {
             const int n = liq.get_dropletlist_size();
             py::array_t<double> out({(py::ssize_t)n, (py::ssize_t)8});
             auto r = out.mutable_unchecked<2>();
             for (int i = 0; i < n; ++i) {
               const Droplet d = liq.get_a_droplet(i);
               const auto x = d.get_xmu();
               const auto p = d.get_pmu();
               for (int k = 0; k < 4; ++k) {
                 r(i, k) = static_cast<double>(x[k]);
                 r(i, 4 + k) = static_cast<double>(p[k]);
               }
             }
             return out;
           },
           R"pbdoc(
             The droplet list as an (M, 8) float64 array.

             Columns are (tau, x, y, eta, E, px, py, pz) -- exactly
             fast_data.liquefier.droplets.COLUMNS, so the result is a DropletArray payload
             with no conversion.

             float64 is emitted even though Jetscape::real is float: the values have already
             been rounded to float, and keeping them wide avoids a second rounding.
           )pbdoc")
#ifdef XSCAPE_DROPLET_FLUID
      .def("droplet_fluid_numpy",
           [](const LiquefierBase &liq) {
             const int n = liq.get_dropletlist_size();
             py::array_t<double> out({(py::ssize_t)n, (py::ssize_t)4});
             auto r = out.mutable_unchecked<2>();
             for (int i = 0; i < n; ++i) {
               const Droplet d = liq.get_a_droplet(i);
               const auto v = d.get_vfluid();
               for (int k = 0; k < 3; ++k) r(i, k) = static_cast<double>(v[k]);
               r(i, 3) = static_cast<double>(d.get_efluid());
             }
             return out;
           },
           "Per droplet (droplets_numpy() order), the background fluid where it was made, "
           "(M, 4) = (vx, vy, vz, e): lab Cartesian velocity and energy density [GeV/fm^3]; "
           "e < 0: not looked up.")
      .def_property_readonly_static("FLUID_COLUMNS", [](py::object) {
        py::tuple t(4);
        for (int i = 0; i < 4; ++i) t[i] = kFluidColumns[i];
        return t;
      }, "Column order of droplet_fluid_numpy(): (vx, vy, vz, e).")
#endif
      .def("add_droplets_numpy",
           [](LiquefierBase &liq,
              py::array_t<double, py::array::c_style | py::array::forcecast> arr) {
             auto buf = arr.request();
             const py::ssize_t nc = buf.ndim == 2 ? buf.shape[1] : 0;
#ifdef XSCAPE_DROPLET_FLUID
             if (nc != 8 && nc != 12)
               throw std::runtime_error(
                   "add_droplets_numpy: expected (M, 8) = (tau, x, y, eta, E, px, py, pz) "
                   "or (M, 12) = those and (vx, vy, vz, e) of the fluid");
#else
             if (nc != 8)
               throw std::runtime_error(
                   "add_droplets_numpy: expected (M, 8) = (tau, x, y, eta, E, px, py, pz)");
#endif
             const double *p = static_cast<double *>(buf.ptr);
             for (py::ssize_t i = 0; i < buf.shape[0]; ++i) {
               std::array<Jetscape::real, 4> xmu, pmu;
               for (int k = 0; k < 4; ++k) {
                 xmu[k] = static_cast<Jetscape::real>(p[i * nc + k]);
                 pmu[k] = static_cast<Jetscape::real>(p[i * nc + 4 + k]);
               }
               Droplet d(xmu, pmu);
#ifdef XSCAPE_DROPLET_FLUID
               if (nc == 12)
                 d.set_fluid({static_cast<Jetscape::real>(p[i * nc + 8]),
                              static_cast<Jetscape::real>(p[i * nc + 9]),
                              static_cast<Jetscape::real>(p[i * nc + 10])},
                             static_cast<Jetscape::real>(p[i * nc + 11]));
#endif
               liq.add_a_droplet(d);
             }
             return (int)buf.shape[0];
           },
           "Append droplets from an (M, 8) array in the droplets_numpy() column order, or "
           "(M, 12) with the fluid's (vx, vy, vz, e) (droplet_fluid_numpy()) after them; "
           "with 8 columns the fluid is unknown (the fluid frame then uses the Bjorken "
           "frame). Used by the replay path.",
           py::arg("arr"))
      .def("get_source",
           [](const LiquefierBase &liq, Jetscape::real tau, Jetscape::real x,
              Jetscape::real y, Jetscape::real eta) {
             std::array<Jetscape::real, 4> jmu = {0.0, 0.0, 0.0, 0.0};
             liq.get_source(tau, x, y, eta, jmu);
             return jmu;
           },
           "Summed source current j^mu [GeV/fm^4] at a Milne point, causality-gated. "
           "This is the reference the pure-Python kernel is checked against.",
           py::arg("tau"), py::arg("x"), py::arg("y"), py::arg("eta"))
#ifdef XSCAPE_LIQUEFIER_GRID_NORMALIZATION
      // ── normalization on the hydro grid (X-SCAPE LiquefierBase) ────────────
      .def("get_normalize_on_hydro_grid", &LiquefierBase::get_normalize_on_hydro_grid,
           "Whether each droplet is normalized on the hydro grid it is sampled on "
           "(<Liquefier><normalize_on_hydro_grid>, default on).")
      .def("set_normalize_on_hydro_grid", &LiquefierBase::set_normalize_on_hydro_grid,
           py::arg("on"))
      .def("droplet_fluxes_numpy",
           [](const LiquefierBase &liq) {
             const int n = liq.get_dropletlist_size();
             py::array_t<double> out(n);
             auto r = out.mutable_unchecked<1>();
             for (int i = 0; i < n; ++i) r(i) = liq.get_droplet_flux(i);
             return out;
           },
           "Per droplet (droplets_numpy() order): the sum of its point-sampled kernel on "
           "the hydro grid, i.e. the fraction of its four-momentum the hydro would receive "
           "without normalization; -1 if it was never normalized (no grid, switched off, or "
           "it never reached a hydro step).  With normalization on, the hydro receives "
           "exactly the droplet (flux > 0, or flux 0: deposited into one cell).")
      .def("normalization_summary", &LiquefierBase::normalization_summary)
      .def("prepare_active_droplets", &LiquefierBase::prepare_active_droplets,
           py::arg("tau_lo"), py::arg("tau_hi"))
      .def("normalize_active_droplets", &LiquefierBase::normalize_active_droplets,
           "Normalize the droplets that deposit within reach of the hydro step at tau "
           "(query times tau, tau + dtau) on the grid of set_hydro_grid().",
           py::arg("tau"), py::arg("dtau"))
      .def("sampled_flux",
           [](const LiquefierBase &liq, const Droplet &d, double tau, double dtau) {
             return liq.sampled_flux(d, tau, dtau);
           },
           "What the hydro grid receives from this droplet as a fraction of its energy.",
           py::arg("droplet"), py::arg("tau"), py::arg("dtau"))
#endif
#ifdef XSCAPE_LIQUEFIER_DROPLET_WEIGHT
      // ── 2+1D: the boost-invariant grid and the moment legs' droplet weights ──
      .def("set_hydro_grid",
           [](LiquefierBase &liq, int nx, int ny, double x_min, double y_min, double dx,
              double dy, int neta, double eta_min, double deta, bool boost_invariant) {
             HydroGrid g;
             g.nx = nx; g.ny = ny; g.neta = neta;
             g.x_min = x_min; g.y_min = y_min; g.eta_min = eta_min;
             g.dx = dx; g.dy = dy; g.deta = deta;
             g.boost_invariant = boost_invariant;
             liq.set_hydro_grid(g);
           },
           "The hydro grid the droplets are normalized on (cell centres x_min + i dx ...). "
           "boost_invariant=True: a 2+1D hydro, neta 1, deta 1, eta_min 0 (the liquefier's "
           "2D mode: the source per unit eta_s).",
           py::arg("nx"), py::arg("ny"), py::arg("x_min"), py::arg("y_min"), py::arg("dx"),
           py::arg("dy"), py::arg("neta") = 1, py::arg("eta_min") = 0.0,
           py::arg("deta") = 1.0, py::arg("boost_invariant") = true)
      .def("boost_invariant", &LiquefierBase::boost_invariant,
           "Whether the hydro grid is 2+1D (the 2D mode).")
      .def("droplet_eta_stats",
           [](const LiquefierBase &liq) {
             const auto st = liq.droplet_eta_stats();
             py::dict d;
             d["n"] = st.n;
             d["sum_e"] = st.sum_e;
             d["eta_mean"] = st.eta_mean;
             d["eta_var"] = st.eta_var;
             return d;
           },
           "Energy-weighted rapidity statistics of the droplets with E > 0: n, sum_e, "
           "eta_mean (the moment legs' eta_c), eta_var.")
      .def("get_source_weighted",
           [](const LiquefierBase &liq, Jetscape::real tau, Jetscape::real x,
              Jetscape::real y, Jetscape::real eta, const std::string &weight,
              double eta_c, bool kernel_moments) {
             DropletWeight w;
             if (weight == "eta_current") {
               w.eta_current = true;
             } else if (!DropletWeight::parse(weight, w)) {
               throw py::value_error("droplet weight '" + weight + "' not understood");
             }
             w.eta_c = eta_c;
             w.kernel_moments = kernel_moments;
             std::array<Jetscape::real, 4> jmu = {0.0, 0.0, 0.0, 0.0};
             liq.get_source(tau, x, y, eta, jmu, &w);
             return jmu;
           },
           "get_source() with each droplet times its weight in u = eta_d - eta_c: '1', "
           "'eta', 'eta+', 'eta-', 'etaN', 'etaN+', 'etaN-' (the moment legs), or 'eta_current' (the "
           "first moment of tau J^eta, in component 3); kernel_moments: the exact source moments "
           "(2D mode).",
           py::arg("tau"), py::arg("x"), py::arg("y"), py::arg("eta"),
           py::arg("weight"), py::arg("eta_c") = 0.0, py::arg("kernel_moments") = false)
      .def_static("droplet_weight",
           [](const std::string &weight, double eta_d, double eta_c) {
             DropletWeight w;
             if (!DropletWeight::parse(weight, w))
               throw py::value_error("droplet weight '" + weight + "' not understood");
             w.eta_c = eta_c;
             return w(eta_d);
           },
           "The weight of a droplet at eta_d (as the moment legs apply it).",
           py::arg("weight"), py::arg("eta_d"), py::arg("eta_c") = 0.0)
#endif
      ;

  // ── CausalLiquefier ───────────────────────────────────────────────────────
  py::class_<CausalLiquefier, LiquefierBase, py::smart_holder>(
      m, "CausalLiquefier",
      "Causal (telegraph) diffusion of deposited energy-momentum.\n"
      "The default constructor reads <Liquefier><CausalLiquefier> from the loaded JETSCAPE "
      "XML; the 4-argument one takes the grid directly and needs no XML.")
      .def(py::init<>())
      .def(py::init<double, double, double, double>(),
           py::arg("dtau"), py::arg("dx"), py::arg("dy"), py::arg("deta"))
      .def_readwrite("dtau", &CausalLiquefier::dtau)
      .def_readwrite("dx", &CausalLiquefier::dx)
      .def_readwrite("dy", &CausalLiquefier::dy)
      .def_readwrite("deta", &CausalLiquefier::deta)
      .def_readwrite("tau_delay", &CausalLiquefier::tau_delay)
      .def_readwrite("time_relax", &CausalLiquefier::time_relax)
      .def_readwrite("d_diff", &CausalLiquefier::d_diff)
      .def_readwrite("width_delta", &CausalLiquefier::width_delta)
      .def_readonly("c_diff", &CausalLiquefier::c_diff)
      .def_readonly("gamma_relax", &CausalLiquefier::gamma_relax)
      // The kernel pieces, so the pure-Python port can be checked term by term against the
      // very C++ a run uses (rather than against a transcribed unit test).
      .def("kernel_rho", &CausalLiquefier::kernel_rho, py::arg("t"), py::arg("r"))
      .def("kernel_j", &CausalLiquefier::kernel_j, py::arg("t"), py::arg("r"))
      .def("rho_smooth", &CausalLiquefier::rho_smooth, py::arg("t"), py::arg("r"))
      .def("rho_delta", &CausalLiquefier::rho_delta, py::arg("t"), py::arg("r"))
      .def("j_smooth", &CausalLiquefier::j_smooth, py::arg("t"), py::arg("r"))
      .def("j_delta", &CausalLiquefier::j_delta, py::arg("t"), py::arg("r"))
      .def("get_ptau", &CausalLiquefier::get_ptau, py::arg("px"), py::arg("pz"), py::arg("eta"))
      .def("get_peta", &CausalLiquefier::get_peta, py::arg("px"), py::arg("pz"), py::arg("eta"))
      .def("set_t_delay", &CausalLiquefier::set_t_delay, py::arg("tau_delay"))
      .def("InitializeParameters", &CausalLiquefier::InitializeParameters,
           "Re-read the XML block and recompute c_diff / gamma_relax.")
#ifdef XSCAPE_CAUSAL_LIQUEFIER_FRAME
      .def_property("bjorken_frame", &CausalLiquefier::get_bjorken_frame,
                    &CausalLiquefier::set_bjorken_frame,
                    "True: the kernel in the frame of the Bjorken flow at the droplet's eta_s "
                    "(<CausalLiquefier><frame>bjorken</frame>, the default); False: the lab "
                    "frame (<frame>lab</frame>).")
#endif
#ifdef XSCAPE_CAUSAL_LIQUEFIER_FLUID_FRAME
      .def_property("frame", &CausalLiquefier::get_frame, &CausalLiquefier::set_frame,
                    "The frame of the causal diffusion: 'bjorken' (the default), 'lab' or "
                    "'fluid' (the background fluid's rest frame at the droplet).")
      .def_readwrite("fluid_e_min", &CausalLiquefier::fluid_e_min_,
                     "fluid frame: below this energy density [GeV/fm^3] at the droplet, the "
                     "Bjorken frame.")
      .def_readwrite("fluid_v_max", &CausalLiquefier::fluid_v_max_,
                     "fluid frame: the cap on the fluid's speed relative to the Bjorken flow.")
      .def("uses_fluid_velocity", &CausalLiquefier::uses_fluid_velocity, py::arg("droplet"),
           "Whether this droplet's kernel is boosted with the fluid's velocity.")
      .def("kernel_frame_velocity", &CausalLiquefier::kernel_frame_velocity,
           py::arg("droplet"),
           "The kernel frame's velocity relative to the Bjorken flow at the droplet (0 for "
           "lab and bjorken).")
#endif
#ifdef XSCAPE_CAUSAL_LIQUEFIER_2D
      .def("kernel_2d",
           [](const CausalLiquefier &l, double tau, double tau_d, double rho) {
             double a, c;
             l.kernel_2d(tau, tau_d, rho, a, c);
             return py::make_tuple(a, c);
           },
           "The kernel integrated over eta_s at transverse distance rho, for a droplet made "
           "at tau_d and a query at tau (2D mode): (A, C), A = int deta' n.j, C = int deta' "
           "n.j cosh(eta'), per unit time (divided by dtau, as smearing_kernel()).",
           py::arg("tau"), py::arg("tau_d"), py::arg("rho"))
      .def("kernel_2d_moments",
           [](const CausalLiquefier &l, double tau, double tau_d, double rho) {
             const auto k = l.kernel_2d_moments(tau, tau_d, rho);
             py::dict d;
             d["a"] = k.a; d["c"] = k.c; d["b"] = k.b; d["bc"] = k.bc; d["s1"] = k.s1;
             return d;
           },
           "The kernel's eta'-moments at rho: a, c (cosh), b (eta'^2), bc (eta'^2 cosh), s1 "
           "(eta' sinh), per unit time.",
           py::arg("tau"), py::arg("tau_d"), py::arg("rho"))
      .def("kernel_2d_lookup",
           [](const CausalLiquefier &l, double tau, double tau_d, double rho) {
             double a, c;
             CausalLiquefier::lookup_2d(*l.kernel_2d_table(tau, tau_d), rho, a, c);
             return py::make_tuple(a, c);
           },
           "kernel_2d() as the 2D mode uses it: interpolated from its radial table.",
           py::arg("tau"), py::arg("tau_d"), py::arg("rho"))
      .def_property("n_rho_2d", &CausalLiquefier::get_n_rho_2d,
                    &CausalLiquefier::set_n_rho_2d,
                    "Radial nodes of the 2D mode's table per (tau, tau_d).")
      .def("get_n_tables_2d", &CausalLiquefier::get_n_tables_2d)
#endif
      .def("params",
           [](const CausalLiquefier &l) {
             py::dict d;
             d["dtau"] = l.dtau;
             d["tau_delay"] = l.tau_delay;
             d["time_relax"] = l.time_relax;
             d["d_diff"] = l.d_diff;
             d["width_delta"] = l.width_delta;
             return d;
           },
           "The five parameters fast_data.liquefier.LiquefierParams needs, read from the "
           "live C++ object rather than duplicated on the Python side.");
}
