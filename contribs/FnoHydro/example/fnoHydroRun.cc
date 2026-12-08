/*******************************************************************************
 * fnoHydroRun.cc -- FnoHydro on its own: TRENTo -> NullPreDynamics -> FnoHydro,
 * no jets and no particlization. The check that FnoHydro builds and runs with a
 * given X-SCAPE build and LibTorch (GLACIER's step 6.10).
 *
 *   fnoHydroRun USER_XML [MAIN_XML]      (MAIN_XML: ../config/jetscape_main.xml)
 *
 * The user XML is config/fno_hydro_run.xml with its <model_file> pointing at a
 * model (models/README.md). After the events, the last event's evolution, which
 * FnoHydro keeps, is read at the centre: the energy density must be positive and
 * the temperature must fall from tau0 + 0.5 to tau0 + 4 fm/c, else the exit code
 * is 1.
 ******************************************************************************/

#include <iostream>
#include <memory>
#include <string>

#include "FnoHydro.h"
#include "JetScape.h"
#include "JetScapeLogger.h"
#include "NullPreDynamics.h"
#include "TrentoInitial.h"

using namespace Jetscape;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: fnoHydroRun USER_XML [MAIN_XML]\n";
    return 2;
  }
  const std::string user_xml = argv[1];
  const std::string main_xml = argc > 2 ? argv[2] : "../config/jetscape_main.xml";

  JetScapeLogger::Instance()->SetDebug(false);
  JetScapeLogger::Instance()->SetRemark(false);
  JetScapeLogger::Instance()->SetVerboseLevel(0);

  auto jetscape = std::make_shared<JetScape>();
  jetscape->SetXMLMainFileName(main_xml);
  jetscape->SetXMLUserFileName(user_xml);

  auto trento = std::make_shared<TrentoInitial>();
  auto preeq = std::make_shared<NullPreDynamics>();
  auto hydro = std::make_shared<FnoHydro>();
  jetscape->Add(trento);
  jetscape->Add(preeq);
  jetscape->Add(hydro);

  jetscape->Init();
  jetscape->Exec();

  // the last event's evolution: FnoHydro::Clear() keeps it after the event
  const double tau0 = preeq->GetPreequilibriumEndTime();
  std::unique_ptr<FluidCellInfo> early, late;
  hydro->GetHydroInfo(tau0 + 0.5, 0., 0., 0., early);
  hydro->GetHydroInfo(tau0 + 4.0, 0., 0., 0., late);
  std::cout << "fnoHydroRun: tau0 = " << tau0 << " fm/c; centre: e = "
            << early->energy_density << " GeV/fm^3, T = " << early->temperature
            << " GeV at tau0 + 0.5; e = " << late->energy_density
            << " GeV/fm^3, T = " << late->temperature << " GeV at tau0 + 4"
            << std::endl;

  jetscape->Finish();

  const bool ok = early->energy_density > 0. && late->temperature > 0. &&
                  early->temperature > late->temperature;
  std::cout << "fnoHydroRun: " << (ok ? "ok" : "FAILED") << std::endl;
  return ok ? 0 : 1;
}
