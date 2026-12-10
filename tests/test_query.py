from watchthis.query import parse


def test_court_drole_sans_romcom():
    c = parse("un film court et drôle, pas de comédie romantique")
    assert c.max_runtime == 100
    assert frozenset({"comedie", "romance"}) in c.exclude
    assert not c.include
    assert "comedie" in c.hints
    assert "romantique" not in c.semantic_text


def test_negation_ni_et_langue_et_decennie():
    c = parse("Un thriller coréen des années 2000, pas d'horreur ni de gore")
    assert (c.year_min, c.year_max) == (2000, 2009)
    assert c.languages == {"ko"}
    assert frozenset({"thriller"}) in c.include
    assert frozenset({"horreur"}) in c.exclude
    assert "horreur" not in c.semantic_text


def test_durees_explicites():
    assert parse("moins de 2h30").max_runtime == 150
    assert parse("moins d'1h45").max_runtime == 105
    assert parse("plus de 2h").min_runtime == 120
    assert parse("under 90 min").max_runtime == 90


def test_annees():
    c = parse("entre 1995 et 2005")
    assert (c.year_min, c.year_max) == (1995, 2005)
    assert parse("avant 1990").year_max == 1989
    assert parse("après 2010").year_min == 2011


def test_ou_garde_plusieurs_groupes_sinon_fusion():
    c = parse("un polar ou un western, pas américain")
    assert set(c.include) == {frozenset({"crime"}), frozenset({"western"})}
    assert c.exclude_languages == {"en"}
    c = parse("une comédie pour regarder en famille")
    assert c.include == [frozenset({"comedie", "famille"})]


def test_description_vide():
    c = parse("")
    assert c.semantic_text == "" and not c.include and c.max_runtime is None
