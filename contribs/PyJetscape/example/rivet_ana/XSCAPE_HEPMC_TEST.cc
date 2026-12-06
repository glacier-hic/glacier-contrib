// example/rivet_ana/XSCAPE_HEPMC_TEST.cc
//
// A minimal end-user Rivet analysis of X-SCAPE HepMC3 files (hadrons_to_hepmc3.py, or
// X-SCAPE's HepMC3 writers): charged hadrons and anti-kT R = 0.4 jets at |eta| < 1, the
// heavy-ion record (impact parameter, N_coll, centrality, the event attribute js_npart),
// and the particles per status (1 final, 2 decayed, 3 hole partons, 4 beams, 120 / 121 hole
// hadrons).  Stock projections (FinalState, ChargedFinalState) take status 1 only: the holes
// are counted here but not subtracted.  An example, not a vetted analysis.
//
// DECAY HISTORY: at present only HepMC3 files made from the hadron files with
// example/prod_AuAu_0_10_jet/hadrons_to_hepmc3.py (jetscape.hepmc3_out) carry the full decay
// history: every decayed hadron (status 2 / 121) with its decay vertex and daughters, the
// decays done when reading (--decay-to, default standard: stable at c*tau > 10 mm).  The
// HepMC3 writers of the C++ X-SCAPE / JETSCAPE framework (JetScapeWriterHepMC, also in a
// runJetscape XML) do not yet: their hadrons have no mother links.  See README.md.
#include "Rivet/Analysis.hh"
#include "Rivet/Projections/ChargedFinalState.hh"
#include "Rivet/Projections/FinalState.hh"
#include "Rivet/Projections/FastJets.hh"
#include "Rivet/Projections/HepMCHeavyIon.hh"

namespace Rivet {

  class XSCAPE_HEPMC_TEST : public Analysis {
  public:
    RIVET_DEFAULT_ANALYSIS_CTOR(XSCAPE_HEPMC_TEST);

    void init() {
      declare(ChargedFinalState(Cuts::abseta < 1.0 && Cuts::pT > 0.2*GeV), "CFS");
      declare(FastJets(FinalState(Cuts::abseta < 1.0), JetAlg::ANTIKT, 0.4), "Jets");
      declare(HepMCHeavyIon(), "HI");
      book(_h_pt, "pt_ch", logspace(30, 0.2, 30.0));
      book(_h_jet, "pt_jet", 25, 10.0, 60.0);
      book(_h_b, "b", 20, 0.0, 10.0);
      book(_h_ncoll, "ncoll", 24, 0.0, 1200.0);
      book(_h_cent, "centrality", 20, 0.0, 100.0);
      book(_h_npart, "npart", 20, 0.0, 400.0);
      for (int s : {1, 2, 3, 4, 120, 121}) book(_c[s], "n_status_" + to_string(s));
    }

    void analyze(const Event& event) {
      // Heavy-ion record: fields the files did not store are -1 (p+p and jet-only files
      // have no record at all; Rivet then warns once per event and returns -1).
      const HepMCHeavyIon& hi = apply<HepMCHeavyIon>(event, "HI");
      if (hi.impact_parameter() >= 0) _h_b->fill(hi.impact_parameter());
      if (hi.Ncoll() >= 0) _h_ncoll->fill(hi.Ncoll());
      if (hi.centrality() >= 0) _h_cent->fill(hi.centrality());
      // the total N_part (GenHeavyIon has only the projectile / target split)
      auto npart = event.genEvent()->attribute<HepMC3::IntAttribute>("js_npart");
      if (npart) _h_npart->fill(npart->value());
      // every particle of the record, holes and hole partons included
      for (ConstGenParticlePtr p : HepMCUtils::particles(event.genEvent())) {
        auto it = _c.find(p->status());
        if (it != _c.end()) it->second->fill();
      }
      // invariant yield 1/(2 pi pT) dN/(dpT deta), |eta| < 1 (deta = 2), per event after finalize
      for (const Particle& p : apply<ChargedFinalState>(event, "CFS").particles())
        _h_pt->fill(p.pT()/GeV, 1.0/(2*M_PI*p.pT()/GeV*2.0));
      for (const Jet& j : apply<FastJets>(event, "Jets").jetsByPt(Cuts::pT > 10*GeV && Cuts::abseta < 0.6))
        _h_jet->fill(j.pT()/GeV);
    }

    void finalize() {
      MSG_INFO("events " << numEvents() << ", sumW " << sumW() << ", sigma "
               << crossSection()/picobarn << " pb, sqrtS " << sqrtS()/GeV << " GeV");
      for (auto& kv : _c) MSG_INFO("status " << kv.first << ": " << kv.second->sumW()/sumW() << " per event");
      // Reentrant (see the .info): scale with sumW() and crossSection() only, so rivet-merge
      // can redo this after adding runs (pTHat bins: one file each, merged without -e).
      scale(_h_pt, 1.0/sumW());                               // per event
      scale(_h_jet, crossSection()/picobarn/sumW());          // pb / GeV
      for (auto& kv : _c) scale(kv.second, 1.0/sumW());
    }

  private:
    Histo1DPtr _h_pt, _h_jet, _h_b, _h_ncoll, _h_cent, _h_npart;
    map<int, CounterPtr> _c;
  };

  RIVET_DECLARE_PLUGIN(XSCAPE_HEPMC_TEST);
}
