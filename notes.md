- Add CONTRIBUTING.md
- Add LICENSE
- Add SECURITY.md
- README.md
    Explicar qual o problema está sendo resolvido

- No __init__.py
    __app__
    __author__
    __version__
    setup log


- Na main
    - Endpoints (ou justificar porque não tem)
        - Treinamento
        - Inferencia
        - Atualizacao
        - Monitoramento
        - Configuracao

    - Exception Handler

Orquestrar os Steps
Utilizar o pytorch lightning e MLFLow, Observabilidade, Rastreio

Em classes que extendem alguma outram em vez de 
super(LSTMModel, self).__init__()
Fazer
super().__init__()
Python 3 não precisa mais passar os parametros