# Tech Challenge - Fase 4
## Desenvolvimento de Modelo LSTM para Previsão de Preços de Ações

## 📋 Visão Geral

Este projeto consiste em desenvolver um modelo preditivo de redes neurais LSTM (Long Short Term Memory) para predizer o valor de fechamento da bolsa de valores de uma empresa à sua escolha, incluindo toda a pipeline de desenvolvimento desde a criação do modelo até o deploy em uma API.

**Importância**: Esta atividade vale 90% da nota de todas as disciplinas da Fase 4.

---

## 🎯 Objetivos

- Criar um modelo de deep learning utilizando LSTM para capturar padrões temporais em dados de preços de ações
- Realizar toda a pipeline de desenvolvimento, desde a criação até o deploy
- Implementar uma API RESTful para servir o modelo
- Configurar monitoramento para rastrear performance em produção

---

## 📦 Entregáveis

1. ✅ Código-fonte do modelo LSTM no repositório GIT + documentação do projeto
2. ✅ Scripts ou contêineres Docker para deploy da API
3. ✅ Link para a API em produção (caso deployada em ambiente de nuvem)
4. ✅ Vídeo mostrando e explicando todo o funcionamento da API

---

## 🚀 Etapas de Desenvolvimento

### Etapa 1: Coleta e Pré-processamento dos Dados

#### 1.1 Coleta de Dados
- **Objetivo**: Obter dados históricos de preços de ações
- **Fonte**: Yahoo Finance (utilizar a biblioteca `yfinance`)
- **Tarefas**:
  - Escolher uma empresa (símbolo da bolsa)
  - Configurar período de início e fim para coleta dos dados
  - Fazer download dos dados históricos
  - Verificar a qualidade dos dados coletados

#### 1.2 Exemplo de Código para Coleta
```python
import yfinance as yf

# Especifique o símbolo da empresa que você vai trabalhar
# Configure data de início e fim da sua base
symbol = 'DIS'  # Substitua pela empresa de sua escolha
start_date = '2018-01-01'
end_date = '2024-07-20'

# Use a função download para obter os dados
df = yf.download(symbol, start=start_date, end=end_date)
```

#### 1.3 Pré-processamento
- Limpeza de dados (valores faltantes, outliers)
- Normalização dos dados
- Preparação para treinamento do modelo (splitting temporal)

---

### Etapa 2: Desenvolvimento do Modelo LSTM

#### 2.1 Construção do Modelo
- **Objetivo**: Implementar um modelo de deep learning utilizando LSTM
- **Tarefas**:
  - Definir arquitetura do modelo LSTM
  - Configurar camadas de entrada
  - Implementar camadas LSTM
  - Adicionar camadas de saída
  - Compilar o modelo com optimizer e loss function adequados

#### 2.2 Treinamento do Modelo
- **Tarefas**:
  - Dividir dados em treino/validação/teste
  - Definir hiperparâmetros iniciais:
    - Número de unidades LSTM
    - Tamanho da janela temporal (window size)
    - Número de épocas
    - Batch size
    - Learning rate
  - Treinar o modelo
  - Monitorar loss durante o treinamento
  - Ajustar hiperparâmetros conforme necessário

#### 2.3 Avaliação do Modelo
- **Métricas a utilizar**:
  - **MAE** (Mean Absolute Error)
  - **RMSE** (Root Mean Square Error)
  - **MAPE** (Mean Absolute Percentage Error)
- **Tarefas**:
  - Avaliar o modelo no conjunto de validação
  - Visualizar previsões vs valores reais
  - Analisar resíduos
  - Ajustar modelo se necessário

---

### Etapa 3: Salvamento e Exportação do Modelo

#### 3.1 Salvar o Modelo
- **Objetivo**: Salvar o modelo treinado em formato adequado para inferência
- **Tarefas**:
  - Salvar o modelo completo (arquitetura + pesos)
  - Considerar formatos:
    - HDF5 (.h5)
    - SavedModel (TensorFlow)
    - ONNX (para interoperabilidade)
  - Salvar também os scalers usados no pré-processamento
  - Documentar as configurações do modelo

---

### Etapa 4: Deploy do Modelo

#### 4.1 Criação da API RESTful
- **Objetivo**: Desenvolver uma API para servir o modelo
- **Framework**: Flask ou FastAPI
- **Tarefas**:
  - Criar estrutura da API
  - Implementar endpoint para receber dados históricos
  - Implementar endpoint para retornar previsões
  - Implementar validação de entrada
  - Adicionar tratamento de erros
  - Documentar a API (Swagger/OpenAPI)

#### 4.2 Estrutura da API (Recomendada)
```python
# Exemplo de endpoints
GET  /health          # Verificar saúde da API
POST /predict        # Receber dados e retornar previsões
GET  /model/info     # Informações sobre o modelo
```

#### 4.3 Containerização
- **Tarefas**:
  - Criar Dockerfile
  - Criar arquivo requirements.txt
  - Criar docker-compose.yml (se necessário)
  - Testar a imagem Docker localmente
  - Otimizar tamanho da imagem

---

### Etapa 5: Escalabilidade e Monitoramento

#### 5.1 Monitoramento
- **Objetivo**: Rastrear performance do modelo em produção
- **Métricas a monitorar**:
  - Tempo de resposta da API
  - Utilização de recursos (CPU, memória)
  - Erros e exceptions
  - Qualidade das previsões (drift detection)
- **Tarefas**:
  - Implementar logging estruturado
  - Configurar métricas no código
  - Considerar uso de ferramentas:
    - Prometheus + Grafana
    - CloudWatch (AWS)
    - Application Insights (Azure)
    - Logging nativo do Python

---

## 📁 Estrutura de Diretórios Recomendada

```
projeto/
│
├── data/
│   ├── raw/                 # Dados brutos coletados
│   ├── processed/           # Dados processados
│   └── models/              # Modelos salvos
│
├── src/
│   ├── data_collection.py   # Script de coleta de dados
│   ├── preprocess.py        # Pré-processamento
│   ├── model.py             # Definição do modelo LSTM
│   ├── train.py             # Script de treinamento
│   └── evaluate.py          # Avaliação do modelo
│
├── api/
│   ├── app.py              # Aplicação Flask/FastAPI
│   ├── routes.py            # Endpoints da API
│   └── utils.py             # Funções auxiliares
│
├── notebooks/
│   └── exploration.ipynb   # Análise exploratória
│
├── tests/
│   ├── test_model.py
│   └── test_api.py
│
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── requirements.txt
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🛠️ Tecnologias e Bibliotecas Recomendadas

### Data Processing & ML
- `pandas` - Manipulação de dados
- `numpy` - Operações numéricas
- `yfinance` - Coleta de dados financeiros
- `scikit-learn` - Pré-processamento e métricas

### Deep Learning
- `tensorflow` ou `keras` - Construção e treinamento do modelo LSTM
- `matplotlib` / `seaborn` - Visualizações

### API Development
- `Flask` ou `FastAPI` - Framework web
- `gunicorn` ou `uvicorn` - Servidor ASGI/WSGI

### DevOps & Deployment
- `Docker` - Containerização
- `Docker Compose` - Orquestração (opcional)

### Monitoring
- `prometheus-client` (opcional)
- Logging nativo Python

---

## 📝 Checklist de Desenvolvimento

### Planejamento
- [ ] Escolher empresa para análise
- [ ] Definir período de dados históricos
- [ ] Definir métricas de avaliação
- [ ] Definir framework da API (Flask/FastAPI)

### Coleta e Análise
- [ ] Coletar dados históricos
- [ ] Analisar qualidade dos dados
- [ ] Realizar análise exploratória
- [ ] Definir features a utilizar

### Modelagem
- [ ] Implementar modelo LSTM
- [ ] Treinar modelo com diferentes hiperparâmetros
- [ ] Avaliar modelo com métricas definidas
- [ ] Validar resultados
- [ ] Salvar melhor modelo

### Deployment
- [ ] Criar estrutura da API
- [ ] Implementar endpoints
- [ ] Adicionar validações e tratamento de erros
- [ ] Configurar logging
- [ ] Criar Dockerfile
- [ ] Testar API localmente

### Documentação
- [ ] Documentar código
- [ ] Criar README explicativo
- [ ] Documentar API
- [ ] Criar documentação de uso

### Entrega Final
- [ ] Subir código no GIT
- [ ] Fazer deploy da API
- [ ] Gravar vídeo explicativo
- [ ] Preparar apresentação
- [ ] Verificar todos os entregáveis

---

## 🎬 Vídeo Demonstrativo

### O vídeo deve incluir:
1. **Apresentação do projeto**
   - Objetivo
   - Empresa escolhida
   - Período de dados

2. **Demonstração do modelo**
   - Explicação da arquitetura LSTM
   - Métricas de desempenho
   - Visualizações das previsões

3. **Demonstração da API**
   - Estrutura da API
   - Exemplos de requisições
   - Respostas e saídas
   - Casos de erro e tratamento

4. **Deploy e Monitoramento**
   - Ambiente de produção
   - Monitoramento de métricas
   - Considerações de escalabilidade

---

## 💡 Dicas e Melhores Práticas

### Desenvolvimento
- Comece com um modelo simples e vá incrementando complexidade
- Use versionamento (Git) desde o início
- Implemente testes unitários para funções críticas
- Documente decisões importantes

### Modelagem
- Faça uma análise exploratória cuidadosa
- Experimente diferentes arquiteturas
- Use early stopping para evitar overfitting
- Valide com dados fora do tempo de treinamento

### API
- Implemente rate limiting
- Adicione autenticação se necessário
- Use HTTPS em produção
- Implemente graceful shutdown

### Deploy
- Otimize o tamanho da imagem Docker
- Use variáveis de ambiente para configurações
- Configure health checks
- Implemente graceful degradation

---

## 📚 Referências Úteis

- Documentação TensorFlow: https://www.tensorflow.org/
- Documentação FastAPI: https://fastapi.tiangolo.com/
- Documentação Flask: https://flask.palletsprojects.com/
- Documentação yfinance: https://pypi.org/project/yfinance/
- Boas práticas de ML em produção: MLOps Guides

---

## ⚠️ Considerações Importantes

1. **Dados Financeiros**: Mercados financeiros são altamente voláteis e imprevisíveis. O modelo deve ser usado como ferramenta auxiliar, não como garantia de lucro.

2. **Performace**: Considere otimizações para ambiente de produção (quantização, batch inference).

3. **Segurança**: Implemente validações robustas de entrada e proteção contra ataques.

4. **Compliance**: Certifique-se de que o uso dos dados está de acordo com os termos de serviço.

---

**Boa sorte no desenvolvimento do projeto! 🚀**

