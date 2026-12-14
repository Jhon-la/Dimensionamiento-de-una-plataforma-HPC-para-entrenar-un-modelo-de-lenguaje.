# Dimensionamiento de una plataforma HPC para entrenar un LLM de 7B

Estimación de la infraestructura necesaria para preentrenar un modelo de lenguaje de 7B parámetros con 1T tokens. La propuesta es un clúster de 8 nodos con 8 GPU H100 cada uno, conectados por InfiniBand NDR.

![Arquitectura propuesta](figuras/arquitectura.png)

## Contenido

- `calculos.py`: coste de cómputo, modelo Roofline, escalabilidad (Amdahl y Gustafson), comunicaciones, almacenamiento y memoria por GPU. Los supuestos están al principio del archivo.
- `figuras.py`: genera las gráficas y los diagramas.
- `figuras/`: imágenes generadas.

## Uso

```bash
pip install numpy matplotlib
python calculos.py
python figuras.py
```

`calculos.py` solo usa la biblioteca estándar.
