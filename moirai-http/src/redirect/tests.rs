use super::*;

const BASE: &str = "http://a/b/c/d;p?q";

#[test]
fn rfc3986_normal_reference_examples_match_section_5_4_1() {
    let base = BASE.parse().expect("valid RFC base");
    let cases = [
        ("g:h", "g:h"),
        ("g", "http://a/b/c/g"),
        ("./g", "http://a/b/c/g"),
        ("g/", "http://a/b/c/g/"),
        ("/g", "http://a/g"),
        ("//g", "http://g"),
        ("?y", "http://a/b/c/d;p?y"),
        ("g?y", "http://a/b/c/g?y"),
        ("#s", "http://a/b/c/d;p?q#s"),
        ("g#s", "http://a/b/c/g#s"),
        ("g?y#s", "http://a/b/c/g?y#s"),
        (";x", "http://a/b/c/;x"),
        ("g;x", "http://a/b/c/g;x"),
        ("g;x?y#s", "http://a/b/c/g;x?y#s"),
        ("", "http://a/b/c/d;p?q"),
        (".", "http://a/b/c/"),
        ("./", "http://a/b/c/"),
        ("..", "http://a/b/"),
        ("../", "http://a/b/"),
        ("../g", "http://a/b/g"),
        ("../..", "http://a/"),
        ("../../", "http://a/"),
        ("../../g", "http://a/g"),
    ];
    for (reference, expected) in cases {
        let resolved = resolve_reference(&base, reference).expect("RFC reference must resolve");
        assert_eq!(resolved, expected);
    }
}

#[test]
fn rfc3986_abnormal_reference_examples_match_section_5_4_2() {
    let base = BASE.parse().expect("valid RFC base");
    let cases = [
        ("../../../g", "http://a/g"),
        ("../../../../g", "http://a/g"),
        ("/./g", "http://a/g"),
        ("/../g", "http://a/g"),
        ("g.", "http://a/b/c/g."),
        (".g", "http://a/b/c/.g"),
        ("g..", "http://a/b/c/g.."),
        ("..g", "http://a/b/c/..g"),
        ("./../g", "http://a/b/g"),
        ("./g/.", "http://a/b/c/g/"),
        ("g/./h", "http://a/b/c/g/h"),
        ("g/../h", "http://a/b/c/h"),
        ("g;x=1/./y", "http://a/b/c/g;x=1/y"),
        ("g;x=1/../y", "http://a/b/c/y"),
        ("g?y/./x", "http://a/b/c/g?y/./x"),
        ("g?y/../x", "http://a/b/c/g?y/../x"),
        ("g#s/./x", "http://a/b/c/g#s/./x"),
        ("g#s/../x", "http://a/b/c/g#s/../x"),
        ("http:g", "http:g"),
    ];
    for (reference, expected) in cases {
        let resolved = resolve_reference(&base, reference).expect("RFC reference must resolve");
        assert_eq!(resolved, expected);
    }
}

#[test]
fn redirect_policy_preserves_or_rewrites_methods_by_status() {
    assert!(redirects_to_get(301, "POST"));
    assert!(redirects_to_get(302, "post"));
    assert!(redirects_to_get(303, "PUT"));
    assert!(!redirects_to_get(303, "HEAD"));
    assert!(!redirects_to_get(307, "POST"));
    assert!(!redirects_to_get(308, "POST"));
    assert!(!redirects_to_get(302, "PUT"));
}

#[test]
fn redirect_headers_remove_destination_and_connection_specific_fields() {
    let headers = [
        ("Host", "old.test"),
        ("Authorization", "secret"),
        ("Cookie", "session"),
        ("Content-Type", "text/plain"),
        ("Content-Length", "7"),
        ("Connection", "X-Private"),
        ("X-Private", "drop"),
        ("X-Test", "keep"),
    ];
    let mut same_origin = RedirectHeaders::new(&headers);
    same_origin.follow(false, false);
    assert_eq!(
        same_origin.as_slice(),
        &[
            ("Authorization", "secret"),
            ("Cookie", "session"),
            ("Content-Type", "text/plain"),
            ("Content-Length", "7"),
            ("X-Test", "keep"),
        ]
    );
    same_origin.follow(true, true);
    assert_eq!(same_origin.as_slice(), &[("X-Test", "keep")]);

    let mut cross_origin = RedirectHeaders::new(&headers);
    cross_origin.follow(true, true);
    assert_eq!(cross_origin.as_slice(), same_origin.as_slice());
}

#[test]
fn redirects_borrow_unchanged_fields_and_reuse_filtered_storage() {
    let original = [
        ("X-Test", "one"),
        ("Authorization", "secret"),
        ("Content-Type", "text/plain"),
    ];
    let mut headers = RedirectHeaders::new(&original);
    headers.follow(false, false);
    assert!(std::ptr::eq(headers.as_slice(), original.as_slice()));
    headers.follow(true, false);
    let address = headers.as_slice().as_ptr();
    assert_eq!(
        headers.as_slice(),
        &[("X-Test", "one"), ("Content-Type", "text/plain")]
    );
    headers.follow(false, true);
    headers.follow(false, false);
    assert_eq!(headers.as_slice(), &[("X-Test", "one")]);
    assert_eq!(headers.as_slice().as_ptr(), address);
}

#[test]
fn redirect_preserves_nominated_field_removal_across_hops() {
    let original = [
        ("Connection", "a, b, c, d"),
        ("connection", "e, F "),
        ("e", "nomination from overflow"),
        ("f", "mixed case"),
        ("X-Keep", "one"),
        ("X-Keep", "two"),
    ];
    let mut headers = RedirectHeaders::new(&original);
    headers.follow(false, false);
    headers.follow(true, true);
    assert_eq!(headers.as_slice(), &[("X-Keep", "one"), ("X-Keep", "two")]);
}

#[test]
fn redirect_location_rejects_empty_unsupported_and_userinfo_targets() {
    let base = RequestUrl::parse(BASE).expect("valid RFC base");
    let empty = base.resolve("").expect_err("empty Location must fail");
    assert_eq!(empty.kind(), io::ErrorKind::InvalidData);

    let unsupported = base
        .resolve("ftp://example.test/x")
        .expect_err("unsupported redirect scheme must fail");
    assert_eq!(unsupported.kind(), io::ErrorKind::InvalidData);

    let userinfo = base
        .resolve("http://user@example.test/x")
        .expect_err("redirect user information must fail");
    assert_eq!(userinfo.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn redirect_fragment_is_not_sent_to_the_origin() {
    let base = RequestUrl::parse(BASE).expect("valid RFC base");
    let resolved = base
        .resolve("../g?x=1#section")
        .expect("HTTP redirect must resolve");
    assert_eq!(resolved.path_and_query(), "/b/g?x=1");
}

#[test]
fn validated_hops_hold_targets_and_compare_effective_origins() {
    let base = RequestUrl::parse("https://[::1]/a/b").expect("valid IPv6 origin");
    let same = base
        .resolve("//[::1]:443/c/d")
        .expect("same effective origin");
    assert!(base.same_origin(&same));
    assert_eq!(same.origin(), base.origin());
    let next = same
        .resolve("../%2e?q=1#fragment")
        .expect("valid relative hop");
    assert_eq!(next.path_and_query(), "/%2e?q=1");
    assert!(next.same_origin(&base));

    let new_port = next.resolve("//[::1]:444/").expect("valid alternate port");
    let new_scheme = next.resolve("http://[::1]:443/").expect("valid new scheme");
    assert!(!new_port.same_origin(&base));
    assert!(!new_scheme.same_origin(&base));
}
