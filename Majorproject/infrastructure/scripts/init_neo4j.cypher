// ============================================================
//  ARIP Neo4j Schema — Constraints, Indexes, and Sample Graph
//  Run via: cypher-shell or Neo4j Browser
// ============================================================

// ─── Node Uniqueness Constraints ────────────────────────────────
CREATE CONSTRAINT paper_id_unique IF NOT EXISTS
FOR (p:Paper) REQUIRE p.id IS UNIQUE;

CREATE CONSTRAINT method_name_unique IF NOT EXISTS
FOR (m:Method) REQUIRE m.name IS UNIQUE;

CREATE CONSTRAINT dataset_name_unique IF NOT EXISTS
FOR (d:Dataset) REQUIRE d.name IS UNIQUE;

CREATE CONSTRAINT author_name_unique IF NOT EXISTS
FOR (a:Author) REQUIRE a.name IS UNIQUE;

CREATE CONSTRAINT metric_name_unique IF NOT EXISTS
FOR (m:Metric) REQUIRE m.name IS UNIQUE;

CREATE CONSTRAINT domain_name_unique IF NOT EXISTS
FOR (d:Domain) REQUIRE d.name IS UNIQUE;

CREATE CONSTRAINT concept_name_unique IF NOT EXISTS
FOR (c:Concept) REQUIRE c.name IS UNIQUE;

// ─── Property Existence Constraints ─────────────────────────────
CREATE CONSTRAINT paper_title_exists IF NOT EXISTS
FOR (p:Paper) REQUIRE p.title IS NOT NULL;

// ─── Indexes for Performance ─────────────────────────────────────
CREATE INDEX paper_year_idx IF NOT EXISTS FOR (p:Paper) ON (p.year);
CREATE INDEX paper_domain_idx IF NOT EXISTS FOR (p:Paper) ON (p.domain);
CREATE INDEX method_type_idx IF NOT EXISTS FOR (m:Method) ON (m.type);
CREATE INDEX dataset_domain_idx IF NOT EXISTS FOR (d:Dataset) ON (d.domain);

// ─── Fulltext Indexes for Search ─────────────────────────────────
CREATE FULLTEXT INDEX paper_fulltext IF NOT EXISTS
FOR (p:Paper) ON EACH [p.title, p.abstract];

CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS
FOR (n:Method|Dataset|Metric|Concept) ON EACH [n.name, n.description];

// ─── Sample Domain Nodes ─────────────────────────────────────────
MERGE (d1:Domain {name: 'Natural Language Processing'})
  SET d1.description = 'Computational linguistics and text understanding';

MERGE (d2:Domain {name: 'Computer Vision'})
  SET d2.description = 'Image and video understanding using neural networks';

MERGE (d3:Domain {name: 'Graph Neural Networks'})
  SET d3.description = 'Deep learning on graph-structured data';

MERGE (d4:Domain {name: 'Reinforcement Learning'})
  SET d4.description = 'Learning through environment interaction and rewards';

MERGE (d5:Domain {name: 'Knowledge Graphs'})
  SET d5.description = 'Structured representation of factual knowledge';

// ─── Sample Method Nodes ─────────────────────────────────────────
MERGE (m1:Method {name: 'Transformer'})
  SET m1.type = 'architecture', m1.year_introduced = 2017,
      m1.description = 'Attention-based sequence-to-sequence architecture';

MERGE (m2:Method {name: 'BERT'})
  SET m2.type = 'pre-trained model', m2.year_introduced = 2018,
      m2.description = 'Bidirectional encoder representations from transformers';

MERGE (m3:Method {name: 'GPT'})
  SET m3.type = 'pre-trained model', m3.year_introduced = 2018,
      m3.description = 'Generative pre-trained transformer';

MERGE (m4:Method {name: 'SciBERT'})
  SET m4.type = 'domain-specific model', m4.year_introduced = 2019,
      m4.description = 'BERT pre-trained on scientific text';

MERGE (m5:Method {name: 'GraphSAGE'})
  SET m5.type = 'graph neural network', m5.year_introduced = 2017,
      m5.description = 'Inductive representation learning on large graphs';

MERGE (m6:Method {name: 'GAT'})
  SET m6.type = 'graph neural network', m6.year_introduced = 2018,
      m6.description = 'Graph attention networks with attention mechanism';

MERGE (m7:Method {name: 'RAG'})
  SET m7.type = 'retrieval augmented', m7.year_introduced = 2020,
      m7.description = 'Retrieval-Augmented Generation for knowledge-intensive tasks';

MERGE (m8:Method {name: 'XGBoost'})
  SET m8.type = 'gradient boosting', m8.year_introduced = 2016,
      m8.description = 'Extreme gradient boosting for tabular data';

// ─── Sample Dataset Nodes ────────────────────────────────────────
MERGE (ds1:Dataset {name: 'SciERC'})
  SET ds1.domain = 'Information Extraction', ds1.size = '500 papers',
      ds1.task = 'Named Entity Recognition, Relation Extraction';

MERGE (ds2:Dataset {name: 'S2ORC'})
  SET ds2.domain = 'Scientific Literature', ds2.size = '136M papers',
      ds2.task = 'Scientific NLP';

MERGE (ds3:Dataset {name: 'SQuAD'})
  SET ds3.domain = 'Question Answering', ds3.size = '100K examples',
      ds3.task = 'Machine Reading Comprehension';

MERGE (ds4:Dataset {name: 'ImageNet'})
  SET ds4.domain = 'Computer Vision', ds4.size = '14M images',
      ds4.task = 'Image Classification';

MERGE (ds5:Dataset {name: 'CORA'})
  SET ds5.domain = 'Graph Learning', ds5.size = '2708 nodes',
      ds5.task = 'Node Classification';

// ─── Sample Metric Nodes ─────────────────────────────────────────
MERGE (met1:Metric {name: 'F1 Score'})
  SET met1.type = 'classification', met1.range = '[0, 1]';

MERGE (met2:Metric {name: 'BLEU'})
  SET met2.type = 'generation', met2.range = '[0, 1]';

MERGE (met3:Metric {name: 'Accuracy'})
  SET met3.type = 'classification', met3.range = '[0, 1]';

MERGE (met4:Metric {name: 'AUC-ROC'})
  SET met4.type = 'classification', met4.range = '[0, 1]';

MERGE (met5:Metric {name: 'Perplexity'})
  SET met5.type = 'language model', met5.range = '[1, inf]';

// ─── Sample Relationships ────────────────────────────────────────
MATCH (m2:Method {name: 'BERT'}), (m1:Method {name: 'Transformer'})
MERGE (m2)-[:EXTENDS {year: 2018}]->(m1);

MATCH (m4:Method {name: 'SciBERT'}), (m2:Method {name: 'BERT'})
MERGE (m4)-[:EXTENDS {year: 2019}]->(m2);

MATCH (m7:Method {name: 'RAG'}), (m2:Method {name: 'BERT'})
MERGE (m7)-[:USES_METHOD {component: 'retriever'}]->(m2);

MATCH (m5:Method {name: 'GraphSAGE'}), (ds5:Dataset {name: 'CORA'})
MERGE (m5)-[:APPLIED_TO]->(ds5);

MATCH (m6:Method {name: 'GAT'}), (ds5:Dataset {name: 'CORA'})
MERGE (m6)-[:APPLIED_TO]->(ds5);

MATCH (m5:Method {name: 'GraphSAGE'}), (met4:Metric {name: 'AUC-ROC'})
MERGE (m5)-[:MEASURED_WITH]->(met4);

MATCH (m4:Method {name: 'SciBERT'}), (ds1:Dataset {name: 'SciERC'})
MERGE (m4)-[:APPLIED_TO]->(ds1);

MATCH (m2:Method {name: 'BERT'}), (ds3:Dataset {name: 'SQuAD'})
MERGE (m2)-[:APPLIED_TO]->(ds3);

MATCH (m7:Method {name: 'RAG'}), (ds2:Dataset {name: 'S2ORC'})
MERGE (m7)-[:APPLIED_TO]->(ds2);

// Domain associations
MATCH (m2:Method {name: 'BERT'}), (d1:Domain {name: 'Natural Language Processing'})
MERGE (m2)-[:BELONGS_TO]->(d1);

MATCH (m4:Method {name: 'SciBERT'}), (d1:Domain {name: 'Natural Language Processing'})
MERGE (m4)-[:BELONGS_TO]->(d1);

MATCH (m5:Method {name: 'GraphSAGE'}), (d3:Domain {name: 'Graph Neural Networks'})
MERGE (m5)-[:BELONGS_TO]->(d3);

MATCH (m6:Method {name: 'GAT'}), (d3:Domain {name: 'Graph Neural Networks'})
MERGE (m6)-[:BELONGS_TO]->(d3);

MATCH (m7:Method {name: 'RAG'}), (d1:Domain {name: 'Natural Language Processing'})
MERGE (m7)-[:BELONGS_TO]->(d1);

MATCH (m8:Method {name: 'XGBoost'}), (d5:Domain {name: 'Knowledge Graphs'})
MERGE (m8)-[:BELONGS_TO]->(d5);
