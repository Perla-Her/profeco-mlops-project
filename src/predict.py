"""Consulta el recomendador de sustitutos desde la terminal.

Uso:
    python -m src.predict "frijol negro"
    python -m src.predict "aceite" 3      # el 2.o argumento es cuántos sustitutos mostrar
"""
import sys

from src.recommender import RUTA_DEFAULT, recomendar

K_POR_DEFECTO = 5
K_MAXIMO = 20


def validar_argumentos(args):
    """Revisa lo que escribió el usuario y devuelve (consulta, k).

    Si algo está mal, lanza ValueError con un mensaje claro.
    """
    if len(args) < 1 or not args[0].strip():
        raise ValueError(
            'Escribe el nombre de un producto. Ejemplo: python -m src.predict "frijol negro"'
        )
    consulta = args[0].strip()

    k = K_POR_DEFECTO
    if len(args) > 1:
        try:
            k = int(args[1])
        except ValueError:
            raise ValueError(
                f"El segundo argumento debe ser un número entero (cuántos sustitutos "
                f"mostrar), pero recibí '{args[1]}'."
            )
        if not 1 <= k <= K_MAXIMO:
            raise ValueError(f"El número de sustitutos debe estar entre 1 y {K_MAXIMO}.")
    return consulta, k


def mostrar_resultado(ref, sust):
    """Imprime el producto de referencia y la lista de sustitutos."""
    print(f"Producto de referencia: {ref['producto']} ({ref['marca']}) "
          f"- ${ref['precio_unitario']:.2f} por {ref['unidad_base']}")
    if sust.empty:
        print("No hay sustitutos más baratos con esa similitud.")
        return
    print("\nSustitutos más baratos:")
    for _, r in sust.iterrows():
        print(f"- {r['producto']} ({r['marca']}): ${r['precio_unitario']:.2f} "
              f"(ahorro {r['ahorro_pct']:.0f}%)")


def main(args=None, ruta=RUTA_DEFAULT):
    """Corre la consulta completa. Devuelve 0 si todo salió bien y 1 si hubo un error."""
    if args is None:
        args = sys.argv[1:]
    try:
        consulta, k = validar_argumentos(args)
        ref, sust = recomendar(consulta, k=k, ruta=ruta)
    except (FileNotFoundError, ValueError) as e:
        # Errores esperados: ya traen un mensaje claro para el usuario.
        print(f"Error: {e}")
        return 1
    except Exception as e:
        # Cualquier otra cosa (por ejemplo, un .pkl dañado) también se explica sin traceback.
        print(f"Error: no se pudo usar el recomendador ({type(e).__name__}). "
              "Puede que el archivo esté dañado; vuelve a generarlo con: python -m src.main")
        return 1

    mostrar_resultado(ref, sust)
    return 0


if __name__ == "__main__":
    sys.exit(main())
