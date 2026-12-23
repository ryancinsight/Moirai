// Internal projection for future adapters with one pinned field and one
// mutable, unpinned field. The declaration only admits named fields and
// doc attributes, so projection cannot be generated for a packed layout.
macro_rules! pin_future {
    (
        $(#[doc = $doc:literal])*
        $visibility:vis struct $adapter:ident<$parameter:ident> {
            #[pin]
            $future:ident: $future_ty:ty,
            $state:ident: $state_ty:ty $(,)?
        }
    ) => {
        $(#[doc = $doc])*
        $visibility struct $adapter<$parameter> {
            $future: $future_ty,
            $state: $state_ty,
        }

        impl<$parameter> $adapter<$parameter> {
            fn project(
                self: ::core::pin::Pin<&mut Self>,
            ) -> (::core::pin::Pin<&mut $future_ty>, &mut $state_ty) {
                // SAFETY: these fields are disjoint. The future is pinned
                // for as long as Self is pinned, and it is dropped in place
                // because the coherence guard below excludes custom Drop.
                // Moving or replacing the separate state field is allowed.
                unsafe {
                    let this = self.get_unchecked_mut();
                    (::core::pin::Pin::new_unchecked(&mut this.$future), &mut this.$state)
                }
            }
        }

        const _: () = {
            // Derive the Unpin condition from the pinned field alone.
            // Keep this witness unnameable so callers cannot implement Unpin
            // for it or bypass that condition.
            $visibility struct PinnedLayout<'scope, $parameter>(
                ::core::marker::PhantomData<&'scope ()>,
                $future_ty,
            );

            // Use an associated type from core so coherence cannot rule out
            // this impl for an explicitly !Unpin specialization. The array
            // exists only in the bound and its item is PinnedLayout.
            impl<'scope, $parameter> ::core::marker::Unpin for $adapter<$parameter>
            where
                <[PinnedLayout<'scope, $parameter>; 1] as
                    ::core::iter::IntoIterator>::Item: ::core::marker::Unpin,
            {}

            trait NoCustomDrop {}

            #[expect(drop_bounds, reason = "the bound exists to make a custom Drop impl overlap and fail coherence")]
            impl<T: ::core::ops::Drop> NoCustomDrop for T {}

            impl<$parameter> NoCustomDrop for $adapter<$parameter> {}

            // Check that the adapter participates in the overlap guard even
            // for a future with no destructor of its own.
            const fn require_guard<T: NoCustomDrop>() {}
            require_guard::<$adapter<::core::future::Ready<()>>>();
        };
    };
}

pub(crate) use pin_future;
