-- Domain model. Names follow the blueprint's schema; additions are marked (+).

CREATE TABLE corpus (tenant_id uuid PRIMARY KEY REFERENCES tenants, seed int NOT NULL, loaded_at timestamptz NOT NULL DEFAULT now());   -- (+) which synthetic corpus is loaded
SELECT enable_tenant_rls('corpus');

CREATE TABLE assignee (assignee_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, name text NOT NULL, UNIQUE (tenant_id, name));
SELECT enable_tenant_rls('assignee');

CREATE TABLE family (family_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, root_number text NOT NULL);
SELECT enable_tenant_rls('family');

-- Papers are searchable prior art too; they live here with doc_type 'paper' (+) and no assignee.
CREATE TABLE patent (patent_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, number text NOT NULL, doc_type text NOT NULL CHECK (doc_type IN ('patent', 'paper')), title text NOT NULL, description text NOT NULL, year int NOT NULL, assignee_id uuid REFERENCES assignee, family_id uuid REFERENCES family, UNIQUE (tenant_id, number));
SELECT enable_tenant_rls('patent');

CREATE TABLE publication (patent_id uuid PRIMARY KEY REFERENCES patent, tenant_id uuid NOT NULL REFERENCES tenants, publication_number text NOT NULL, kind_code text NOT NULL, published_year int NOT NULL);
SELECT enable_tenant_rls('publication');

CREATE TABLE claim (claim_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, patent_id uuid NOT NULL REFERENCES patent, claim_no int NOT NULL, text text NOT NULL, independent boolean NOT NULL, UNIQUE (patent_id, claim_no));
SELECT enable_tenant_rls('claim');

CREATE TABLE claim_element (claim_id uuid NOT NULL REFERENCES claim, element_no int NOT NULL, text text NOT NULL, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (claim_id, element_no));   -- written by the claim parser at ingest
SELECT enable_tenant_rls('claim_element');

CREATE TABLE inventor (inventor_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, patent_id uuid NOT NULL REFERENCES patent, name text NOT NULL);
SELECT enable_tenant_rls('inventor');

CREATE TABLE citation (citing_id uuid NOT NULL REFERENCES patent, cited_id uuid NOT NULL REFERENCES patent, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (citing_id, cited_id));
SELECT enable_tenant_rls('citation');
CREATE INDEX citation_cited ON citation (cited_id);

CREATE TABLE classification (patent_id uuid NOT NULL REFERENCES patent, cpc text NOT NULL, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (patent_id, cpc));
SELECT enable_tenant_rls('classification');

CREATE TABLE search_session (session_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, title text NOT NULL, claim_text text NOT NULL, elements jsonb NOT NULL, method text NOT NULL, results jsonb NOT NULL, created_by uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), signed_off_by uuid, signed_off_at timestamptz, sign_off_note text);   -- (+) attorney sign-off
SELECT enable_tenant_rls('search_session');

CREATE TABLE evidence_match (session_id uuid NOT NULL REFERENCES search_session ON DELETE CASCADE, patent_id uuid NOT NULL REFERENCES patent, element_no int NOT NULL, score real NOT NULL, disclosed boolean NOT NULL, passage text NOT NULL, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (session_id, patent_id, element_no));
SELECT enable_tenant_rls('evidence_match');
