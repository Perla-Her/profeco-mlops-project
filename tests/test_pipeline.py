"""Tests básicos del pipeline (rol QA).

Usan una muestra real (las primeras 2000 filas) de data/raw/proyecto.csv.
Si ese archivo no existe, los tests se saltan con un aviso.

Para correrlos, desde la raíz del proyecto:
    python -m pytest -v
"""
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    cargar_catalogo,
    cargar_datos,
    calcular_precio_unitario,
    preparar_datos,
    sacar_cantidad,
)
from src.predict import main, validar_argumentos
from src.recommender import entrenar_recomendador, recomendar

RUTA_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "proyecto.csv"
FILAS_MUESTRA = 2000


@pytest.fixture(scope="module")
def muestra_csv(tmp_path_factory):
    """Guarda una muestra pequeña del CSV real en una carpeta temporal."""
    if not RUTA_CSV.exists():
        pytest.skip(f"Falta el CSV en {RUTA_CSV}")
    muestra = pd.read_csv(RUTA_CSV, nrows=FILAS_MUESTRA)
    ruta = tmp_path_factory.mktemp("datos") / "muestra.csv"
    muestra.to_csv(ruta, index=False)
    return ruta


@pytest.fixture(scope="module")
def recomendador(muestra_csv, tmp_path_factory):
    """Entrena el recomendador con la muestra y lo guarda en una carpeta temporal.

    Así los tests no tocan los modelos reales de la carpeta models/.
    """
    config = {"data_path": str(muestra_csv), "random_state": 42, "sample_size": None}
    df = cargar_catalogo(config)
    ruta = tmp_path_factory.mktemp("modelos") / "recomendador.pkl"
    config["recommender_path"] = str(ruta)
    metricas = entrenar_recomendador(df, config)
    return ruta, metricas, df


# Test 1: la limpieza de datos no deja la tabla vacía.
def test_datos_limpios_no_estan_vacios(muestra_csv):
    df = preparar_datos(muestra_csv)

    assert len(df) > 0
    assert "precio_unitario" in df.columns
    assert df["precio_unitario"].notna().all()


# Test 2: un producto de "1 Kg. Granel" debe costar lo mismo por kilo que su precio.
def test_precio_unitario_de_un_kilo_es_el_precio(muestra_csv):
    df = cargar_datos(muestra_csv)
    df = df[df["presentacion"] == "1 Kg. Granel"].copy()
    if df.empty:
        pytest.skip("La muestra no trae filas con presentación '1 Kg. Granel'")

    df = sacar_cantidad(df)
    df = calcular_precio_unitario(df)

    assert (df["unidad_base"] == "kg").all()
    assert (df["precio_unitario"] == df["precio"]).all()


# Test 3: el recomendador se entrena y se guarda en un archivo .pkl.
def test_recomendador_se_entrena_y_se_guarda(recomendador):
    ruta, metricas, _ = recomendador

    assert ruta.exists()
    assert metricas["n_productos"] > 0


# Test 4: los sustitutos recomendados son más baratos y de la misma unidad.
def test_sustitutos_son_mas_baratos_y_misma_unidad(recomendador):
    ruta, _, df = recomendador
    productos = df["producto"].drop_duplicates().head(30)

    total_sustitutos = 0
    for producto in productos:
        try:
            ref, sust = recomendar(producto, k=5, ruta=ruta)
        except ValueError:
            continue  # ese producto no tuvo ningún parecido; pasamos al siguiente
        total_sustitutos += len(sust)
        assert (sust["precio_unitario"] < ref["precio_unitario"]).all()
        assert (sust["unidad_base"] == ref["unidad_base"]).all()

    assert total_sustitutos > 0  # revisamos al menos un sustituto de verdad


# Test 5: los errores se explican con mensajes claros (sin traceback).
def test_errores_con_mensaje_claro(tmp_path, capsys):
    # Argumentos inválidos: texto en lugar de número, consulta vacía.
    with pytest.raises(ValueError, match="número entero"):
        validar_argumentos(["aceite", "abc"])
    with pytest.raises(ValueError, match="Escribe el nombre"):
        validar_argumentos(["   "])

    # Modelo que no existe: debe decir qué hacer y devolver código 1.
    ruta_falsa = tmp_path / "no_existe.pkl"
    codigo = main(["aceite"], ruta=ruta_falsa)
    mensaje = capsys.readouterr().out

    assert codigo == 1
    assert "python -m src.main" in mensaje
