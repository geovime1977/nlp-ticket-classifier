"""
NLP Pipeline — Classificação de Chamados de Suporte
Caso C: Categorizar automaticamente tickets de suporte em português.
Stack: TF-IDF + sklearn (LinearSVC / LogisticRegression) + avaliação completa
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ══════════════════════════════════════════════════════════
# 1. CORPUS DE TREINAMENTO
# ══════════════════════════════════════════════════════════

CORPUS = {
    'faturamento': [
        "não consigo emitir nota fiscal",
        "cobrança indevida no meu cartão",
        "fatura duplicada no mês de março",
        "boleto não foi gerado",
        "erro ao tentar pagar a assinatura",
        "preciso de segunda via da nota fiscal",
        "desconto não foi aplicado na cobrança",
        "cancelamento de cobrança recorrente",
        "débito automático não está funcionando",
        "reembolso não foi processado",
        "valor cobrado está diferente do contrato",
        "meu plano foi alterado sem autorização",
        "cobrança de plano cancelado continua",
        "nota fiscal com CNPJ errado",
        "preciso alterar data de vencimento da fatura",
        "recebi cobrança duplicada este mês",
        "o boleto venceu e não consigo gerar outro",
        "minha fatura está com valor incorreto",
        "não recebi o comprovante de pagamento",
        "como faço para obter reembolso do valor pago",
        "cobrança foi feita antes do prazo acordado",
        "o sistema não reconhece meu pagamento",
        "preciso de nota fiscal em nome da empresa",
        "fui cobrado pelo plano errado",
        "meu cartão foi cobrado mas o acesso não foi liberado",
        "como solicito isenção de imposto na nota fiscal",
        "preciso parcelar o pagamento em atraso",
        "a fatura do mês passado está duplicada",
        "não consigo alterar os dados de pagamento",
        "o sistema continua cobrando após o cancelamento",
        "preciso do histórico de faturas dos últimos 12 meses",
        "meu código de barras não funciona no banco",
        "como cancelo a renovação automática do plano",
        "recebi cobrança indevida de serviço não contratado",
        "a nota fiscal não chegou por email",
        "quero alterar o CNPJ da nota fiscal",
        "meu desconto de fidelidade não foi aplicado",
        "o pagamento via pix não foi reconhecido",
        "como faço para atualizar os dados de cobrança",
        "fui cobrado em dólar mas meu contrato é em reais",
    ],
    'acesso': [
        "não consigo fazer login na plataforma",
        "esqueci minha senha e não recebo o email de recuperação",
        "minha conta foi bloqueada",
        "erro 403 ao tentar acessar o sistema",
        "usuário não encontrado ao fazer login",
        "autenticação de dois fatores não está funcionando",
        "token expirado ao tentar acessar",
        "não consigo redefinir minha senha",
        "acesso negado após atualização do sistema",
        "sessão expira muito rapidamente",
        "não consigo criar novo usuário no painel",
        "login com Google não está funcionando",
        "meu usuário foi desativado incorretamente",
        "erro ao tentar acessar via celular",
        "link de convite expirou",
        "minha senha não é aceita mesmo após redefinir",
        "o código de verificação por SMS não chega",
        "não consigo acessar minha conta há dois dias",
        "o link de reset de senha retorna erro 404",
        "meu email foi trocado sem minha autorização",
        "não consigo acessar pelo aplicativo mobile",
        "a tela de login fica em loop infinito",
        "meu IP foi bloqueado incorretamente",
        "não recebo o código de autenticação por email",
        "como habilitar o acesso para um novo colaborador",
        "o usuário administrador não tem mais acesso",
        "não consigo fazer login após a migração do sistema",
        "minha conta expirou mas ainda estou no período pago",
        "erro ao fazer login com Microsoft Azure AD",
        "o sistema pede reautenticação a cada 5 minutos",
        "não consigo acessar o painel administrativo",
        "meu login funciona no computador mas não no celular",
        "a autenticação biométrica parou de funcionar",
        "como liberar acesso para usuário temporário",
        "o sistema não aceita minha nova senha",
        "minha conta foi bloqueada após tentativas de login",
        "não consigo acessar após mudança de email",
        "o token de API expirou e não consigo renovar",
        "erro de certificado ao tentar acessar",
        "minha conta aparece como inativa incorretamente",
    ],
    'bug': [
        "botão de salvar não está funcionando",
        "tela trava ao carregar relatório",
        "dados não estão sendo salvos corretamente",
        "gráfico mostra informações erradas",
        "exportação de CSV está vazia",
        "notificações não chegam por email",
        "aplicativo fecha sozinho ao abrir",
        "integração com API retorna erro 500",
        "sincronização travada há dois dias",
        "campo de data aceita datas inválidas",
        "dashboard não atualiza os dados",
        "filtro de busca retorna resultados errados",
        "erro ao fazer upload de arquivo PDF",
        "webhook não está sendo disparado",
        "cálculo de métricas está incorreto",
        "a página demora mais de 30 segundos para carregar",
        "o sistema duplica registros ao salvar",
        "relatório gerado está com dados de outro cliente",
        "o botão de exportar PDF não aparece",
        "os dados somem após atualizar a página",
        "erro 500 ao tentar criar novo projeto",
        "a busca avançada retorna sempre zero resultados",
        "o sistema aceita datas futuras onde não deveria",
        "campos obrigatórios não são validados",
        "o gráfico de pizza mostra porcentagens erradas",
        "notificações push chegam com atraso de horas",
        "o sistema não calcula corretamente o total",
        "erro ao importar planilha Excel",
        "o menu lateral não abre no mobile",
        "a ordenação da tabela não funciona",
        "fotos enviadas ficam corrompidas",
        "integração com Zapier retorna timeout",
        "o sistema não salva o filtro personalizado",
        "ao clicar em exportar o arquivo vem vazio",
        "os emails de notificação têm links quebrados",
        "o campo de texto não aceita caracteres especiais",
        "o sistema trava ao tentar deletar registro",
        "valores decimais são arredondados incorretamente",
        "a paginação da lista pula alguns registros",
        "o sistema esquece as preferências salvas",
    ],
    'duvida': [
        "como faço para exportar meus dados",
        "qual é o limite de usuários no meu plano",
        "como configuro a integração com o Slack",
        "é possível personalizar os relatórios",
        "qual é a política de cancelamento",
        "como funciona o período de trial",
        "posso ter mais de um administrador",
        "como adicionar membros ao time",
        "onde encontro a documentação da API",
        "qual é o SLA de suporte do meu plano",
        "como mudar de plano mensal para anual",
        "quais formatos de arquivo são suportados",
        "como configurar alertas automáticos",
        "é possível fazer backup dos dados",
        "como integrar com o Google Analytics",
        "qual é a diferença entre os planos básico e premium",
        "como funciona o armazenamento de dados",
        "é possível usar em múltiplos dispositivos",
        "como configurar permissões por usuário",
        "quais países são suportados",
        "como funciona a migração de dados do sistema anterior",
        "onde vejo o histórico de alterações",
        "é possível conectar com meu ERP",
        "como funciona o suporte durante o fim de semana",
        "qual é o tempo de resposta do suporte técnico",
        "como configuro notificações por SMS",
        "é possível criar campos personalizados",
        "como funciona a sincronização entre dispositivos",
        "qual é o limite de armazenamento por plano",
        "como faço para convidar colaboradores externos",
        "onde encontro os termos de uso e privacidade",
        "como funciona o controle de versões de documentos",
        "é possível agendar relatórios automáticos",
        "como exportar dados para o Power BI",
        "qual é a política de retenção de dados",
        "como configurar a autenticação SSO",
        "é possível usar a API sem limite de requisições",
        "como funciona o modo offline do aplicativo",
        "como faço auditoria de ações dos usuários",
        "qual é o suporte para conformidade com a LGPD",
    ],
    'cancelamento': [
        "quero cancelar minha assinatura",
        "como faço para encerrar minha conta",
        "não quero mais usar o serviço",
        "desejo cancelar antes do próximo ciclo",
        "quero solicitar o cancelamento imediato",
        "como faço o downgrade do plano",
        "quero pausar minha assinatura por 3 meses",
        "quero cancelar e receber reembolso proporcional",
        "como remover meus dados ao cancelar",
        "cancele minha conta definitivamente",
        "não renovar automaticamente no próximo ciclo",
        "quero cancelar o plano enterprise",
        "gostaria de encerrar o contrato anual antes do prazo",
        "nossa empresa está encerrando as atividades",
        "vamos migrar para outro sistema e precisamos cancelar",
        "quero cancelar mas manter os dados exportados",
        "como faço para não ser cobrado no próximo mês",
        "desejo fazer o downgrade para o plano gratuito",
        "quero encerrar a parceria antes do término do contrato",
        "solicito o cancelamento por insatisfação",
        "como funciona o processo de cancelamento",
        "quero cancelar mas continuar usando até o fim do período pago",
        "preciso cancelar todas as contas da minha equipe",
        "como cancelo o plano sem perder os dados",
        "quero cancelar a renovação automática apenas",
        "solicito rescisão contratual por inadimplência resolvida",
        "gostaria de encerrar minha assinatura premium",
        "como cancelo antes de ser cobrado novamente",
        "quero cancelar um usuário específico do time",
        "desejo cancelar e receber confirmação por escrito",
        "como faço para cancelar o plano corporativo",
        "quero cancelar após o período de carência",
        "nosso departamento foi encerrado e precisamos cancelar",
        "solicito cancelamento e devolução dos dados",
        "como cancelar sem entrar em contato por telefone",
        "quero cancelar a assinatura anual e receber reembolso",
        "precisamos encerrar todas as licenças ativas",
        "como faço o cancelamento em conformidade com a LGPD",
        "quero cancelar por insatisfação com o suporte",
        "solicito o encerramento do contrato vigente",
    ],
}

# ══════════════════════════════════════════════════════════
# 2. AUGMENTAÇÃO CONTROLADA
# ══════════════════════════════════════════════════════════

SUBSTITUTIONS = [
    ("não consigo",      "estou com problema para"),
    ("não consigo",      "impossível"),
    ("não consigo",      "não estou conseguindo"),
    ("quero",            "gostaria de"),
    ("quero",            "preciso"),
    ("como faço",        "como posso"),
    ("como faço",        "qual o procedimento para"),
    ("preciso",          "necessito"),
    ("meu plano",        "minha assinatura"),
    ("sistema",          "plataforma"),
    ("plataforma",       "sistema"),
    ("erro",             "problema"),
    ("está funcionando", "funciona"),
    ("solicito",         "gostaria de solicitar"),
]

def augment(text: str) -> list[str]:
    results = {text}
    for orig, repl in SUBSTITUTIONS:
        if orig in text:
            results.add(text.replace(orig, repl, 1))
    return list(results)

rows = []
for category, templates in CORPUS.items():
    for template in templates:
        for variant in augment(template):
            rows.append({'text': variant, 'category': category})

df = pd.DataFrame(rows).drop_duplicates('text').reset_index(drop=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset: {len(df):,} tickets")
print(f"Distribuição por categoria:")
print(df['category'].value_counts().to_string())

# ══════════════════════════════════════════════════════════
# 3. SPLIT ESTRATIFICADO
# ══════════════════════════════════════════════════════════

X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['category'],
    test_size=0.2, random_state=42, stratify=df['category']
)
print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

# ══════════════════════════════════════════════════════════
# 4. PIPELINES TF-IDF + CLASSIFICADOR
# ══════════════════════════════════════════════════════════

def make_tfidf(ngram_range=(1, 2), max_features=15_000):
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents='unicode',
        analyzer='word',
        token_pattern=r'\b\w+\b',
        min_df=2,
    )

models = {
    'Naive Bayes (unigrams)': Pipeline([
        ('tfidf', make_tfidf(ngram_range=(1, 1))),
        ('clf',   MultinomialNB(alpha=0.1)),
    ]),
    'Logistic Regression (1-2grams)': Pipeline([
        ('tfidf', make_tfidf(ngram_range=(1, 2))),
        ('clf',   LogisticRegression(C=5, max_iter=1000, random_state=42)),
    ]),
    'LinearSVC (1-2grams)': Pipeline([
        ('tfidf', make_tfidf(ngram_range=(1, 2))),
        ('clf',   CalibratedClassifierCV(
                      LinearSVC(C=1, max_iter=2000, random_state=42))),
    ]),
}

# ══════════════════════════════════════════════════════════
# 5. CROSS-VALIDATION
# ══════════════════════════════════════════════════════════

print(f"\n--- Comparação de modelos (F1-macro, 5-fold CV) ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results_cv = {}
for name, pipeline in models.items():
    scores = cross_val_score(pipeline, X_train, y_train,
                             cv=cv, scoring='f1_macro', n_jobs=-1)
    results_cv[name] = scores
    print(f"  {name:<38}  F1={scores.mean():.4f}  (±{scores.std():.4f})")

# ══════════════════════════════════════════════════════════
# 6. TREINAR O MELHOR MODELO
# ══════════════════════════════════════════════════════════

best_name     = max(results_cv, key=lambda k: results_cv[k].mean())
best_pipeline = models[best_name]
best_pipeline.fit(X_train, y_train)
y_pred = best_pipeline.predict(X_test)

print(f"\n{'='*60}")
print(f"  RESULTADO — NLP TICKET CLASSIFICATION")
print(f"  Melhor modelo: {best_name}")
print(f"{'='*60}")
print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"  F1-macro : {f1_score(y_test, y_pred, average='macro'):.4f}")

print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, digits=3))

# ══════════════════════════════════════════════════════════
# 7. MATRIZ DE CONFUSÃO
# ══════════════════════════════════════════════════════════

CATS = sorted(df['category'].unique())
cm   = confusion_matrix(y_test, y_pred, labels=CATS)
print(f"  Matriz de Confusão (linhas=real, colunas=predito):")
print(f"  {'':>15}" + "".join(f"{c[:5]:>8}" for c in CATS))
for i, cat in enumerate(CATS):
    print(f"  {cat:>15}" + "".join(f"{cm[i][j]:>8}" for j in range(len(CATS))))

# ══════════════════════════════════════════════════════════
# 8. TOP TOKENS POR CATEGORIA
# ══════════════════════════════════════════════════════════

print(f"\n--- Top 5 tokens por categoria ---")
tfidf = best_pipeline.named_steps['tfidf']
clf   = best_pipeline.named_steps['clf']

if hasattr(clf, 'coef_'):
    coef, classes = clf.coef_, clf.classes_
elif hasattr(clf, 'calibrated_classifiers_'):
    base   = clf.calibrated_classifiers_[0].estimator
    coef   = base.coef_
    classes = clf.classes_
else:
    coef = None

if coef is not None:
    feat_names = np.array(tfidf.get_feature_names_out())
    for i, cat in enumerate(classes):
        top = " | ".join(feat_names[np.argsort(coef[i])[-5:][::-1]])
        print(f"  {cat:<15}: {top}")

# ══════════════════════════════════════════════════════════
# 9. DEMO — NOVOS TICKETS
# ══════════════════════════════════════════════════════════

print(f"\n--- Classificação de novos tickets ---")
new_tickets = [
    "não estou conseguindo acessar minha conta desde ontem",
    "fui cobrado duas vezes no mês passado",
    "o botão de exportar PDF não aparece na tela",
    "como configuro o webhook para receber notificações",
    "quero encerrar meu contrato no final do mês",
    "a sincronização entre os dispositivos está travada",
    "preciso da nota fiscal referente ao pagamento de abril",
    "como adiciono um novo usuário ao time",
]

preds  = best_pipeline.predict(new_tickets)
probas = best_pipeline.predict_proba(new_tickets)

print(f"\n  {'Ticket':<52} {'Categoria':>14} {'Confiança':>10}")
print(f"  {'-'*79}")
for ticket, pred, proba in zip(new_tickets, preds, probas):
    print(f"  {ticket[:50]:<52} {pred:>14} {proba.max():>9.1%}")
