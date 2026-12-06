// example/rivet_ana/XSCAPE_PI0_TRACE.cc
//
// Shows that a pi0 can be traced in X-SCAPE HepMC3 files with the decay history
// (hadrons_to_hepmc3.py --decay-to standard on base-level hadron files): the pi0 is in the
// record as a decayed particle (status 2) with its photons as daughters, so Rivet's
// UnstableParticles finds it (as STAR_2014_I1253360 does) and every final photon knows its
// mother.  Counts, in 0.8 < eta < 2.0 (STAR's window):
//   - pi0 found by UnstableParticles (decayed ones only; a pi0 left stable is not returned);
//   - pi0 that are final (status 1): stored stable, invisible to UnstableParticles;
//   - final photons, and how many of them come from a pi0;
//   - the gamma-gamma mass of each decayed pi0's photon pair, and its momentum balance;
//   - blind, as an experiment would: the invariant mass of every pair of final photons
//     (E > 1 GeV each, pair pT > 5 GeV), with no use of the record's links, and the pairs in
//     the pi0 peak (0.115-0.155 GeV) whose two photons do share a pi0 mother.
// Files without the decay history: legacy jets (Pythia decayed the pi0, only the photons were
// written) give no pi0 at all; --decay-to base gives final pi0 and no photons from them.
//
// DECAY HISTORY: at present only HepMC3 files made from the hadron files with
// hadrons_to_hepmc3.py carry it; the HepMC3 writers of the C++ X-SCAPE / JETSCAPE framework do
// not yet.  An example, not a vetted analysis.
#include "Rivet/Analysis.hh"
#include "Rivet/Projections/FinalState.hh"
#include "Rivet/Projections/UnstableParticles.hh"

namespace Rivet {

  class XSCAPE_PI0_TRACE : public Analysis {
  public:
    RIVET_DEFAULT_ANALYSIS_CTOR(XSCAPE_PI0_TRACE);

    void init() {
      const Cut win = Cuts::eta > 0.8 && Cuts::eta < 2.0;
      declare(UnstableParticles(win && Cuts::pid == PID::PI0), "PI0");
      declare(FinalState(win), "FS");
      book(_h_mgg, "m_gammagamma", 60, 0.120, 0.150);
      book(_h_pt, "pi0_pt", {5., 6., 7., 8., 9., 10., 12., 16.});
      book(_h_blind, "m_gammagamma_blind", 60, 0.0, 0.30);
      for (const string& c : vector<string>{"pi0_decayed", "pi0_final", "pi0_to_gg", "pi0_unbalanced",
                                             "photons", "photons_from_pi0",
                                             "pairs_peak", "pairs_side", "pairs_peak_true"})
        book(_c[c], c);
    }

    void analyze(const Event& event) {
      for (const Particle& pi0 : apply<UnstableParticles>(event, "PI0").particles()) {
        _c["pi0_decayed"]->fill();
        _h_pt->fill(pi0.pT()/GeV);
        const Particles kids = pi0.children();
        FourMomentum sum;
        for (const Particle& k : kids) sum += k.momentum();
        if ((sum - pi0.momentum()).p3().mod() > 1e-3 * pi0.E()) _c["pi0_unbalanced"]->fill();
        if (kids.size() == 2 && kids[0].pid() == PID::PHOTON && kids[1].pid() == PID::PHOTON) {
          _c["pi0_to_gg"]->fill();
          _h_mgg->fill((kids[0].momentum() + kids[1].momentum()).mass()/GeV);
        }
      }
      Particles gam;
      for (const Particle& p : apply<FinalState>(event, "FS").particles()) {
        if (p.pid() == PID::PI0) _c["pi0_final"]->fill();
        if (p.pid() != PID::PHOTON) continue;
        _c["photons"]->fill();
        if (p.hasParentWith(Cuts::pid == PID::PI0)) _c["photons_from_pi0"]->fill();
        if (p.E() > 1*GeV) gam.push_back(p);
      }
      // blind reconstruction: all photon pairs, no links used
      for (size_t i = 0; i < gam.size(); ++i)
        for (size_t j = i + 1; j < gam.size(); ++j) {
          const FourMomentum pair = gam[i].momentum() + gam[j].momentum();
          if (pair.pT() < 5*GeV) continue;
          const double m = pair.mass()/GeV;
          _h_blind->fill(m);
          if (m > 0.115 && m < 0.155) {
            _c["pairs_peak"]->fill();
            // only to check the answer afterwards: do the two photons share a pi0 mother?
            const Particles pi = gam[i].parents(), pj = gam[j].parents();
            if (!pi.empty() && !pj.empty() && pi[0].pid() == PID::PI0 && isSame(pi[0], pj[0]))
              _c["pairs_peak_true"]->fill();
          } else if (m > 0.20 && m < 0.24) _c["pairs_side"]->fill();
        }
    }

    void finalize() {
      auto n = [&](const string& c) { return _c[c]->sumW(); };
      MSG_INFO("events " << numEvents() << " in 0.8 < eta < 2.0: pi0 found by UnstableParticles "
               << n("pi0_decayed") << " (to gamma gamma " << n("pi0_to_gg") << ", momentum not balanced "
               << n("pi0_unbalanced") << "); pi0 final (status 1) " << n("pi0_final")
               << "; final photons " << n("photons") << ", from a pi0 " << n("photons_from_pi0"));
      MSG_INFO("blind photon pairs (E > 1 GeV, pair pT > 5 GeV): in the pi0 peak 0.115-0.155 GeV "
               << n("pairs_peak") << ", in a side band of the same width 0.20-0.24 GeV " << n("pairs_side")
               << "; peak pairs from one pi0 (checked with the links) " << n("pairs_peak_true"));
      if (_h_mgg->sumW() > 0)
        MSG_INFO("gamma-gamma mass of the decayed pi0: mean " << _h_mgg->xMean() << " GeV");
      for (auto& kv : _c) scale(kv.second, 1.0/sumW());       // per event
      scale(_h_pt, crossSection()/millibarn/sumW());
    }

  private:
    Histo1DPtr _h_mgg, _h_pt, _h_blind;
    map<string, CounterPtr> _c;
  };

  RIVET_DECLARE_PLUGIN(XSCAPE_PI0_TRACE);
}
