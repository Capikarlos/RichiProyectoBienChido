import pandas as pd
import streamlit as st
from inferencia import FEATURES, cargarArtefactos, estimarEncuentro

st.set_page_config(
    page_title='DungeonBalance AI | Estimador D&D 5e',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown(
    """
    <style>
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #1b1f2a 0%, #2c1623 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #d6d9e0;
        margin: 0;
    }
    .badge-dif {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #ffffff;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def obtenerArtefactos():
    return cargarArtefactos('.')


try:
    art = obtenerArtefactos()
except Exception as err:
    st.error(f'No se pudieron cargar los artefactos del proyecto: {err}')
    st.info('Verifica que existan las carpetas data/, models/, results/ y figures/ junto a app.py.')
    st.stop()

# Estado inicial de sesion y controles del formulario
st.session_state.setdefault('consultas', 0)
st.session_state.setdefault('ultimo', None)
st.session_state.setdefault('historial', [])

clavesWidget = ['w_p_n', 'w_p_hp_max', 'w_p_hp_ini', 'w_p_ac', 'w_p_lv', 'w_m_n', 'w_m_hp_max', 'w_m_ac']
ini = art['ejemploIni']
for idx, clave in enumerate(clavesWidget):
    if clave not in st.session_state:
        st.session_state[clave] = int(ini[idx]) if idx in (0, 5) else float(ini[idx])


def cargarEscenario():
    nombre = st.session_state.get('escenario_sel')
    vals = art['escenarios'].get(nombre)
    if vals:
        for idx, clave in enumerate(clavesWidget):
            st.session_state[clave] = int(vals[idx]) if idx in (0, 5) else float(vals[idx])


# --- Barra lateral ---
with st.sidebar:
    st.markdown('### 🛡️ DungeonBalance AI')
    st.caption('IPN – UPIIT Campus Tlaxcala · Redes Neuronales y Aprendizaje Profundo')
    st.divider()
    st.markdown('**Resumen del modelo activo**')
    st.write(f"- Arquitectura: **MLP Dos Ramas** (2,465 params)")
    st.write(f"- Semilla seleccionada (val): **{art['semilla']}**")
    st.write(f"- Dataset: **FIREBALL** (CC BY 4.0)")
    st.write(f"- Particion sin fuga: **{art['nTrain']}** train / **{art['nVal']}** val / **{art['nTest']}** test")
    st.write(f"- Modelos cargados: **{len(art['modelosComp'])}**")
    st.divider()
    st.metric('Consultas en esta sesion', st.session_state['consultas'])
    if st.session_state['historial']:
        if st.button('Limpiar historial de sesion', use_container_width=True):
            st.session_state['historial'] = []
            st.session_state['ultimo'] = None
            st.session_state['consultas'] = 0
            st.rerun()

# --- Encabezado principal ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">DungeonBalance AI</div>
        <p class="hero-sub">
            Estimacion de dificultad de encuentros de Dungeons &amp; Dragons 5e mediante una red neuronal de dos ramas entrenada sobre registros reales de FIREBALL (Avrae).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Indicadores clave del experimento ---
tabPrincipal = art['tablas'].get('principal')
tabAblacion = art['tablas'].get('ablacion')

maeDosRamas = '0.2400 ± 0.0100'
redLineal = '5.50 %'
if tabPrincipal is not None and 'modelo' in tabPrincipal.columns:
    filaDr = tabPrincipal[tabPrincipal['modelo'] == 'Dos ramas']
    if len(filaDr):
        maeDosRamas = f"{filaDr['MAE_mean'].iloc[0]:.4f} ± {filaDr['MAE_std'].iloc[0]:.4f}"
if tabAblacion is not None and 'reduccion_pct' in tabAblacion.columns:
    valRed = tabAblacion['reduccion_pct'].dropna()
    if len(valRed):
        redLineal = f"{valRed.iloc[0]:.2f} %"

k1, k2, k3, k4 = st.columns(4)
k1.metric('Encuentros validos extraidos', f"{art['nTotal']:,}")
k2.metric('Muestra sin fuga (train/val/test)', f"{art['nTrain'] + art['nVal'] + art['nTest']:,}")
k3.metric('MAE Dos Ramas (3 semillas)', maeDosRamas)
k4.metric('Reduccion MAE vs Lineal', redLineal, delta='Hipotesis >= 5 %')

# --- Navegacion por pestanas ---
tSim, tRes, tErr, tArq = st.tabs([
    'Simulador en vivo',
    'Resultados y ablacion',
    'Analisis de errores y EDA',
    'Arquitectura y metodologia',
])

# ==============================================================================
# PESTANA 1: SIMULADOR EN VIVO
# ==============================================================================
with tSim:
    st.subheader('Configurar encuentro')
    cPre1, cPre2 = st.columns([3, 1])
    with cPre1:
        st.selectbox(
            'Cargar un escenario de ejemplo (tomado de entrenamiento o caso limite):',
            list(art['escenarios'].keys()),
            key='escenario_sel',
        )
    with cPre2:
        st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
        st.button('Aplicar escenario', on_click=cargarEscenario, use_container_width=True)

    colForm, colOut = st.columns([1.15, 1], gap='large')

    with colForm:
        with st.form('form_encuentro'):
            cA, cM = st.columns(2)
            with cA:
                st.markdown('#### Aventureros')
                pN = st.number_input('Numero de aventureros', min_value=1, max_value=9, step=1, key='w_p_n', help='Cantidad de personajes jugadores (1 a 9).')
                pHpMax = st.number_input('PV maximos del grupo', min_value=1.0, max_value=3150.0, step=5.0, key='w_p_hp_max', help='Suma de puntos de vida maximos del grupo.')
                pHpIni = st.number_input('PV iniciales del grupo', min_value=0.0, max_value=3150.0, step=5.0, key='w_p_hp_ini', help='Suma de PV con los que inicia el grupo (<= PV maximos).')
                pAc = st.number_input('CA media del grupo', min_value=1.0, max_value=38.0, step=0.5, key='w_p_ac', help='Clase de Armadura promedio de los aventureros.')
                pLv = st.number_input('Nivel medio del grupo', min_value=1.0, max_value=20.0, step=0.5, key='w_p_lv', help='Nivel promedio del grupo (1 a 20).')

            with cM:
                st.markdown('#### Monstruos')
                mN = st.number_input('Numero de monstruos', min_value=1, max_value=50, step=1, key='w_m_n', help='Cantidad total de enemigos iniciales (1 a 50).')
                mHpMax = st.number_input('PV maximos enemigos', min_value=1.0, max_value=20000.0, step=5.0, key='w_m_hp_max', help='Suma de puntos de vida maximos de todos los monstruos.')
                mAc = st.number_input('CA media enemigos', min_value=1.0, max_value=38.0, step=0.5, key='w_m_ac', help='Clase de Armadura promedio de los enemigos.')
                st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
                diag = st.checkbox(
                    'Modo diagnostico',
                    value=False,
                    help='Si hay menos de 5 casos comparables en entrenamiento, muestra ademas la salida cruda de baja confianza.',
                )

            enviado = st.form_submit_button('Estimar dificultad', type='primary', use_container_width=True)

        if enviado:
            vals = [pN, pHpMax, pHpIni, pAc, pLv, mN, mHpMax, mAc]
            res = estimarEncuentro(vals, art, diagnostico=diag)
            if not res['ok']:
                st.error(res['error'])
            else:
                st.session_state['ultimo'] = res
                st.session_state['consultas'] += 1
                st.session_state['historial'].insert(0, {
                    'Aventureros': int(pN),
                    'Nivel': round(float(pLv), 1),
                    'PV grupo': round(float(pHpMax), 1),
                    'Monstruos': int(mN),
                    'PV enemigos': round(float(mHpMax), 1),
                    'Soporte': res['soporte'],
                    'Fiable': 'Si' if res['fiable'] else 'No',
                    'PV finales': f"{res['pvFinalPct']:.1%}" if res['pvFinalPct'] is not None else 'Abstencion',
                    'Dificultad': f"{res['dificultadPct']:.1%}" if res['dificultadPct'] is not None else '—',
                })
                st.session_state['historial'] = st.session_state['historial'][:10]

    with colOut:
        st.markdown('#### Diagnostico del encuentro')
        ultimo = st.session_state['ultimo']
        if ultimo is None:
            st.info('Ajusta los parametros o selecciona un escenario predefinido y pulsa **Estimar dificultad** para ver la prediccion.')
        else:
            st.markdown(
                f'<span class="badge-dif" style="background-color: {ultimo["color"]};">{ultimo["etiqueta"]}</span>',
                unsafe_allow_html=True,
            )

            if ultimo['fiable']:
                m1, m2, m3 = st.columns(3)
                m1.metric('PV finales estimados', f"{ultimo['pvFinalPct']:.1%}")
                m2.metric('PV restantes aprox.', f"{ultimo['pvFinal']:.1f}")
                m3.metric('Dificultad (1 - y)', f"{ultimo['dificultadPct']:.1%}")
                st.progress(ultimo['pvFinalPct'], text=f"Salud estimada del grupo al terminar: {ultimo['pvFinalPct']:.1%}")
                st.success(ultimo['mensaje'])
            else:
                st.warning(ultimo['mensaje'])
                if ultimo['pvFinalPct'] is not None:
                    m1, m2 = st.columns(2)
                    m1.metric('Salida cruda (baja confianza)', f"{ultimo['pvFinalPct']:.1%}")
                    m2.metric('Dificultad cruda (1 - y)', f"{ultimo['dificultadPct']:.1%}")
                    st.progress(ultimo['pvFinalPct'])

            s1, s2 = st.columns(2)
            s1.metric('Casos comparables (soporte)', ultimo['soporte'], help='Minimo 5 casos comparables en entrenamiento para emitir prediccion fiable.')
            s2.metric('Razon PV enemigos / grupo', f"{ultimo['ratio']:.2f}x")

            if ultimo['comparativa']:
                st.markdown('**Comparativa de modelos para esta consulta**')
                dfComp = pd.DataFrame([
                    {
                        'Modelo': nom,
                        'PV finales (%)': round(100 * val, 1),
                        'Dificultad (%)': round(100 * (1 - val), 1),
                    }
                    for nom, val in ultimo['comparativa'].items()
                ])
                st.dataframe(dfComp, use_container_width=True, hide_index=True)

    if st.session_state['historial']:
        st.divider()
        st.markdown('#### Historial de consultas de esta sesion')
        st.dataframe(pd.DataFrame(st.session_state['historial']), use_container_width=True, hide_index=True)

# ==============================================================================
# PESTANA 2: RESULTADOS Y ABLACION
# ==============================================================================
with tRes:
    st.subheader('Comparacion en conjunto de prueba (3 semillas: 42, 123, 2026)')
    if tabPrincipal is not None:
        st.dataframe(tabPrincipal, use_container_width=True, hide_index=True)

    if tabAblacion is not None:
        st.markdown('#### Prueba de hipotesis y ablacion')
        st.dataframe(tabAblacion, use_container_width=True, hide_index=True)

    st.info(
        '**Lectura critica de resultados:** La red de dos ramas reduce el MAE relativo en **5.50 %** frente a la regresion lineal '
        '(0.2400 vs 0.2540), cumpliendo descriptivamente la hipotesis en esta particion. Sin embargo, empata en la practica con '
        'Random Forest (0.2400) y la MLP plana (0.2407). Las variables de monstruos si aportan valor claro (+0.0390 en MAE al quitarlas). '
        'Todos los modelos obtienen R² negativo debido al cambio de distribucion entre entrenamiento (media 61.8 %) y prueba (media 80.4 %).'
    )

    cFig1, cFig2 = st.columns(2)
    with cFig1:
        if 'comparacion' in art['figuras']:
            st.image(str(art['figuras']['comparacion']), caption='MAE en prueba (media ± DE, 3 semillas)', use_container_width=True)
    with cFig2:
        if 'curvas' in art['figuras']:
            st.image(str(art['figuras']['curvas']), caption='Curvas de aprendizaje en validacion', use_container_width=True)

    cFig3, cFig4 = st.columns(2)
    with cFig3:
        if 'perdida_entrenamiento' in art['figuras']:
            st.image(str(art['figuras']['perdida_entrenamiento']), caption='Perdida MSE en entrenamiento', use_container_width=True)
    with cFig4:
        tabLr = art['tablas'].get('ajuste_lr')
        if tabLr is not None:
            st.markdown('**Seleccion de tasa de aprendizaje en validacion (semilla 42)**')
            st.dataframe(tabLr, use_container_width=True, hide_index=True)

    tabSem = art['tablas'].get('semillas')
    if tabSem is not None:
        with st.expander('Ver detalle por semilla en prueba (prueba_por_semilla.csv)'):
            st.dataframe(tabSem, use_container_width=True, hide_index=True)

# ==============================================================================
# PESTANA 3: ANALISIS DE ERRORES Y EDA
# ==============================================================================
with tErr:
    st.subheader('Analisis de errores en prueba (Dos Ramas, semilla 123)')
    cE1, cE2, cE3 = st.columns(3)
    with cE1:
        if 'pred_real' in art['figuras']:
            st.image(str(art['figuras']['pred_real']), caption='Prediccion vs valor real', use_container_width=True)
    with cE2:
        if 'residuos' in art['figuras']:
            st.image(str(art['figuras']['residuos']), caption='Residuos en prueba', use_container_width=True)
    with cE3:
        if 'hist_residuos' in art['figuras']:
            st.image(str(art['figuras']['hist_residuos']), caption='Distribucion de residuos', use_container_width=True)

    colErr1, colErr2 = st.columns([1.5, 1])
    with colErr1:
        tabErr = art['tablas'].get('errores')
        if tabErr is not None and 'error_abs' in tabErr.columns:
            st.markdown('#### Top 10 encuentros con mayor error absoluto')
            st.dataframe(tabErr.nlargest(10, 'error_abs').round(4), use_container_width=True, hide_index=True)
    with colErr2:
        tabNivel = art['tablas'].get('error_nivel')
        if tabNivel is not None:
            st.markdown('#### Error medio por rango de nivel')
            st.dataframe(tabNivel, use_container_width=True, hide_index=True)
        tabPart = art['tablas'].get('particiones')
        if tabPart is not None:
            st.markdown('#### Particion sin fuga (0 canales/jugadores compartidos)')
            st.dataframe(tabPart, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader('Analisis exploratorio (entrenamiento) y auditoria de extraccion')
    cEda1, cEda2 = st.columns(2)
    with cEda1:
        if 'distribucion' in art['figuras']:
            st.image(str(art['figuras']['distribucion']), caption='Distribucion de PV finales en entrenamiento', use_container_width=True)
    with cEda2:
        if 'correlacion' in art['figuras']:
            st.image(str(art['figuras']['correlacion']), caption='Matriz de correlacion en entrenamiento', use_container_width=True)

    cAud1, cAud2 = st.columns(2)
    with cAud1:
        tabAud = art['tablas'].get('auditoria')
        if tabAud is not None:
            st.markdown('**Auditoria de extraccion desde FIREBALL**')
            st.dataframe(tabAud, use_container_width=True, hide_index=True)
    with cAud2:
        tabDesc = art['tablas'].get('descriptivos')
        if tabDesc is not None:
            st.markdown('**Estadisticos descriptivos (entrenamiento)**')
            st.dataframe(tabDesc, use_container_width=True, hide_index=True)

# ==============================================================================
# PESTANA 4: ARQUITECTURA Y METODOLOGIA
# ==============================================================================
with tArq:
    st.subheader('Arquitectura propuesta: MLP de Dos Ramas')
    cA1, cA2 = st.columns([1, 1.2])
    with cA1:
        if 'arquitectura' in art['figuras']:
            st.image(str(art['figuras']['arquitectura']), caption='Diagrama de flujo de la red TwoBranch', use_container_width=True)
        tabLote = art['tablas'].get('prueba_lote')
        if tabLote is not None:
            st.markdown('**Verificacion de aprendizaje en lote pequeno (16 casos)**')
            st.dataframe(tabLote, use_container_width=True, hide_index=True)
    with cA2:
        tabArq = art['tablas'].get('arquitecturas')
        if tabArq is not None:
            st.markdown('**Detalle de capas y parametros**')
            st.dataframe(tabArq, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown('#### Protocolo experimental, etica y limitaciones')
    st.markdown(
        """
        - **Fuente y licencia:** Dataset FIREBALL (Zhu et al., ACL 2023), registros anonimizados de partidas de D&D 5e en Avrae/Discord bajo licencia **CC BY 4.0**. No se almacenan ni muestran nombres de jugadores ni textos de chat.
        - **Prevencion de fuga de datos:** Particion agrupada por canal de Discord (semilla 56) eliminando cualquier encuentro con controladores compartidos entre `train`, `val` y `test`. `StandardScaler` ajustado exclusivamente con entrenamiento; el conjunto de prueba se evaluo una sola vez.
        - **Limitaciones:** El modelo solo observa 8 variables agregadas iniciales (sin daño por turno, hechizos, CR, resistencias ni decisiones tacticas), y el 73.7 % del entrenamiento corresponde a combates de un solo aventurero. Por ello se incorpora una guardia de soporte (>= 5 casos comparables) y se aclara que la salida no mide diversion ni probabilidad de TPK.
        """
    )

    if art['config']:
        with st.expander('Ver configuracion experimental completa (configuracion.json)'):
            st.json(art['config'])