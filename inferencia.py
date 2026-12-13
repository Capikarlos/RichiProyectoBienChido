from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

P_COLS = ['p_n', 'p_hp_max', 'p_hp_inicial', 'p_ac_media', 'p_nivel_medio']
M_COLS = ['m_n', 'm_hp_max', 'm_ac_media']
FEATURES = P_COLS + M_COLS
NP, NM = len(P_COLS), len(M_COLS)


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TwoBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Sequential(nn.Linear(NP, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.m = nn.Sequential(nn.Linear(NM, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(32, 32), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.head(torch.cat([self.p(x[:, :NP]), self.m(x[:, NP:])], dim=1)).squeeze(-1)


def _cargarCheckpoint(ruta):
    try:
        return torch.load(ruta, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(ruta, map_location='cpu')


def contarSoporte(valores, referencia):
    v = np.asarray(valores, dtype=float)
    ref = np.asarray(referencia, dtype=float)
    fuera = [FEATURES[i] for i in range(8) if v[i] < ref[:, i].min() or v[i] > ref[:, i].max()]
    ratio = float(v[6] / v[1])
    ratioRef = ref[:, 6] / ref[:, 1]
    mask = (
        (ref[:, 0] == v[0])
        & (np.abs(ref[:, 4] - v[4]) <= 1)
        & (np.abs(ref[:, 5] - v[5]) <= 2)
        & (ratioRef >= ratio / 2)
        & (ratioRef <= ratio * 2)
    )
    return int(mask.sum()), ratio, fuera


def _construirEscenarios(xTrain):
    """Elige escenarios reales de entrenamiento con soporte comprobado + un caso extremo."""
    soporteTodos = []
    for i in range(len(xTrain)):
        s, r, f = contarSoporte(xTrain[i], xTrain)
        soporteTodos.append((s, i, int(xTrain[i, 0]), r, len(f)))

    # 1) Encuentro grupal (2+ aventureros) con mayor soporte disponible
    grupales = [t for t in soporteTodos if t[2] >= 2 and t[4] == 0]
    grupales.sort(key=lambda t: (-t[0], abs(t[3] - 1.0)))

    # 2) Encuentro individual (1 aventurero) con mayor soporte disponible
    solos = [t for t in soporteTodos if t[2] == 1 and t[4] == 0]
    solos.sort(key=lambda t: (-t[0], abs(t[3] - 1.0)))

    # 3) Mejor encuentro general con soporte >= 5 (para cargar por defecto)
    validos = [t for t in soporteTodos if t[0] >= 5 and t[4] == 0]
    validos.sort(key=lambda t: (-t[0], -t[2]))

    escenarios = {}
    if grupales and grupales[0][0] >= 5:
        idx = grupales[0][1]
        escenarios[f'Grupo equilibrado ({grupales[0][2]} aventureros, soporte={grupales[0][0]})'] = [float(v) for v in xTrain[idx]]

    if solos and solos[0][0] >= 5:
        idx = solos[0][1]
        escenarios[f'Combate individual (1 aventurero, soporte={solos[0][0]})'] = [float(v) for v in xTrain[idx]]

    if validos:
        # Buscar un encuentro exigente dentro de soporte (mayor ratio HP enemigos/grupo)
        exigentes = sorted(validos, key=lambda t: (-t[3], -t[0]))
        idx = exigentes[0][1]
        escenarios[f'Encuentro exigente (ratio HP={exigentes[0][3]:.2f}, soporte={exigentes[0][0]})'] = [float(v) for v in xTrain[idx]]
    elif solos:
        idx = solos[0][1]
        escenarios['Encuentro tipico de entrenamiento'] = [float(v) for v in xTrain[idx]]

    # Caso extremo intencional para demostrar la guardia de abstencion
    escenarios['Caso extremo (fuera de soporte / demostracion de guardia)'] = [2.0, 58.0, 58.0, 16.0, 2.0, 7.0, 500.0, 16.0]

    # El escenario por defecto siempre sera el primero (garantizado con soporte >= 5 si existe)
    ejemploIni = next(iter(escenarios.values()))
    return escenarios, ejemploIni


def _leerCsvOpcional(ruta, **kwargs):
    if ruta.is_file():
        try:
            return pd.read_csv(ruta, **kwargs)
        except Exception:
            return None
    return None


def _leerJsonOpcional(ruta):
    if ruta.is_file():
        try:
            return json.loads(ruta.read_text(encoding='utf-8'))
        except Exception:
            return None
    return None


def cargarArtefactos(baseDir='.'):
    base = Path(baseDir)
    rutaModelo = base / 'models' / 'dos_ramas.pt'
    rutaScaler = base / 'models' / 'scaler.joblib'
    rutaCsv = base / 'data' / 'encuentros.csv'
    if not rutaCsv.is_file():
        rutaCsv = base / 'data' / 'encuentros_reproducibles.csv'
    rutaIndices = base / 'results' / 'indices.npz'

    if not rutaModelo.is_file():
        raise FileNotFoundError(f'No se encontro {rutaModelo}.')
    if not rutaCsv.is_file() or not rutaIndices.is_file():
        raise FileNotFoundError('Faltan data/encuentros.csv o results/indices.npz.')

    ckpt = _cargarCheckpoint(rutaModelo)
    stateDict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    semilla = int(ckpt.get('semilla', 123)) if isinstance(ckpt, dict) else 123

    modelo = TwoBranch()
    modelo.load_state_dict(stateDict)
    modelo.eval()

    df = pd.read_csv(rutaCsv)
    npz = np.load(rutaIndices)
    idxTrain = npz['train']
    idxVal = npz['val'] if 'val' in npz else np.array([], dtype=int)
    idxTest = npz['test'] if 'test' in npz else np.array([], dtype=int)
    xTrain = df.iloc[idxTrain][FEATURES].to_numpy(dtype=np.float32)

    scaler = None
    if rutaScaler.is_file():
        try:
            scaler = joblib.load(rutaScaler)
            scaler.transform(xTrain[:1])
        except Exception:
            scaler = None
    if scaler is None:
        scaler = StandardScaler().fit(xTrain)

    # Cargar modelos complementarios de la misma semilla para comparativa en vivo
    modelosComp = {'Dos ramas (propuesto)': modelo}
    rutaMlp = base / 'models' / f'MLP_{semilla}.pt'
    if rutaMlp.is_file():
        try:
            mMlp = MLP(len(FEATURES))
            sd = _cargarCheckpoint(rutaMlp)
            mMlp.load_state_dict(sd['state_dict'] if isinstance(sd, dict) and 'state_dict' in sd else sd)
            mMlp.eval()
            modelosComp['MLP (una rama)'] = mMlp
        except Exception:
            pass

    for nombre, archivo in [
        ('Random Forest', f'Random_Forest_{semilla}.joblib'),
        ('Regresion lineal', f'Regresion_lineal_{semilla}.joblib'),
    ]:
        rutaJob = base / 'models' / archivo
        if rutaJob.is_file():
            try:
                mCl = joblib.load(rutaJob)
                mCl.predict(scaler.transform(xTrain[:1]))
                modelosComp[nombre] = mCl
            except Exception:
                pass

    escenarios, ejemploIni = _construirEscenarios(xTrain)

    resDir = base / 'results'
    figDir = base / 'figures'
    tablas = {
        'principal': _leerCsvOpcional(resDir / 'tabla_principal.csv'),
        'ablacion': _leerCsvOpcional(resDir / 'ablacion_hipotesis.csv'),
        'semillas': _leerCsvOpcional(resDir / 'prueba_por_semilla.csv'),
        'validacion': _leerCsvOpcional(resDir / 'validacion.csv'),
        'ajuste_lr': _leerCsvOpcional(resDir / 'ajuste_lr.csv'),
        'particiones': _leerCsvOpcional(resDir / 'particiones.csv'),
        'auditoria': _leerCsvOpcional(resDir / 'auditoria_extraccion.csv'),
        'descriptivos': _leerCsvOpcional(resDir / 'descriptivos.csv'),
        'arquitecturas': _leerCsvOpcional(resDir / 'arquitecturas.csv'),
        'errores': _leerCsvOpcional(resDir / 'errores.csv'),
        'error_nivel': _leerCsvOpcional(resDir / 'error_por_nivel.csv'),
        'prueba_lote': _leerCsvOpcional(resDir / 'prueba_lote.csv'),
        'calidad': _leerCsvOpcional(resDir / 'calidad.csv'),
    }
    config = _leerJsonOpcional(resDir / 'configuracion.json') or {}
    extraccion = _leerJsonOpcional(resDir / 'extraccion.json') or _leerJsonOpcional(base / 'data' / 'extraccion.json') or {}

    figuras = {}
    for nombreFig in [
        'arquitectura', 'comparacion', 'curvas', 'perdida_entrenamiento',
        'distribucion', 'correlacion', 'pred_real', 'residuos', 'hist_residuos'
    ]:
        pFig = figDir / f'{nombreFig}.png'
        if pFig.is_file():
            figuras[nombreFig] = pFig

    return {
        'modelo': modelo,
        'modelosComp': modelosComp,
        'scaler': scaler,
        'xTrain': xTrain,
        'semilla': semilla,
        'escenarios': escenarios,
        'ejemploIni': ejemploIni,
        'nTotal': len(df),
        'nTrain': len(idxTrain),
        'nVal': len(idxVal),
        'nTest': len(idxTest),
        'tablas': tablas,
        'config': config,
        'extraccion': extraccion,
        'figuras': figuras,
    }


def _predecirModelo(modelo, scaler, vector):
    xSc = scaler.transform(vector.reshape(1, -1).astype(np.float32)).astype(np.float32)
    if isinstance(modelo, nn.Module):
        modelo.eval()
        with torch.no_grad():
            pred = float(modelo(torch.from_numpy(xSc)).item())
    else:
        pred = float(modelo.predict(xSc)[0])
    return float(np.clip(pred, 0.0, 1.0))


def clasificarDificultad(dificultadPct):
    if dificultadPct < 0.20:
        return 'Trivial / Baja', '#2e7d32'
    if dificultadPct < 0.40:
        return 'Moderada', '#1565c0'
    if dificultadPct < 0.65:
        return 'Exigente / Alta', '#ef6c00'
    return 'Muy exigente', '#c62828'


def estimarEncuentro(valores, artefactos, diagnostico=False):
    v = np.asarray(valores, dtype=float)
    if v.shape != (8,) or not np.isfinite(v).all():
        return {'ok': False, 'error': 'Entrada invalida: se requieren ocho numeros finitos.'}

    if (v[0] < 1 or v[5] < 1 or not v[0].is_integer() or not v[5].is_integer()
            or v[1] <= 0 or not 0 <= v[2] <= v[1] or v[6] <= 0
            or not 1 <= v[4] <= 20 or min(v[3], v[7]) <= 0):
        return {
            'ok': False,
            'error': 'Entrada invalida. Verifica participantes (>=1), PV (0 <= iniciales <= maximos), nivel (1-20) y CA (>0).'
        }

    soporte, ratio, fuera = contarSoporte(v, artefactos['xTrain'])
    detalle = f'Casos comparables en entrenamiento: {soporte}. Razon de PV enemigos/grupo: {ratio:.2f}.'

    pred = _predecirModelo(artefactos['modelo'], artefactos['scaler'], v)
    comparativa = {
        nom: _predecirModelo(mod, artefactos['scaler'], v)
        for nom, mod in artefactos['modelosComp'].items()
    }

    fiable = (not fuera) and (soporte >= 5)
    etiqueta, color = clasificarDificultad(1.0 - pred)

    if not fiable:
        msg = 'SIN ESTIMACION FIABLE: combinacion poco representada en entrenamiento. ' + detalle
        if fuera:
            msg += ' Fuera de rango en: ' + ', '.join(fuera) + '.'
        if diagnostico:
            msg += f' Salida cruda no fiable de la red: {pred:.1%}.'
        msg += ' No se puede inferir probabilidad de TPK.'
        return {
            'ok': True,
            'fiable': False,
            'pvFinalPct': pred if diagnostico else None,
            'pvFinal': pred * float(v[1]) if diagnostico else None,
            'dificultadPct': (1.0 - pred) if diagnostico else None,
            'etiqueta': etiqueta if diagnostico else 'Sin estimacion fiable',
            'color': color if diagnostico else '#b26a00',
            'soporte': soporte,
            'ratio': ratio,
            'fuera': fuera,
            'comparativa': comparativa if diagnostico else {},
            'mensaje': msg,
            'entradas': v.tolist(),
        }

    msg = (
        f'PV finales estimados: {pred:.1%} (~{pred * v[1]:.1f} PV del grupo). '
        f'Deficit respecto a PV maximos: {1 - pred:.1%}. {detalle} '
        'Estimacion exploratoria basada en FIREBALL; no es probabilidad de victoria ni TPK.'
    )
    return {
        'ok': True,
        'fiable': True,
        'pvFinalPct': pred,
        'pvFinal': pred * float(v[1]),
        'dificultadPct': 1.0 - pred,
        'etiqueta': etiqueta,
        'color': color,
        'soporte': soporte,
        'ratio': ratio,
        'fuera': fuera,
        'comparativa': comparativa,
        'mensaje': msg,
        'entradas': v.tolist(),
    }